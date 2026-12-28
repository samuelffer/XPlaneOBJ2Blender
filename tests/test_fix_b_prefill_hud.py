"""FIX-B regression test (0.14.1): prefill + unreferenced HUD quad roundtrip.

Run with:
  run_with_xp2b.sh 4.4.0 work/tests/test_fix_b_prefill_hud.py

Builds a minimal aircraft folder in a temp dir — one normal OBJ, one
prefill OBJ (slot flags 289, like the F-14's slot 72), and one OBJ no
slot references (a legacy ATTR_cockpit_hud quad, like the F-14's
F-14D_hud_image.obj) — imports it through the .acf operator and
re-exports everything with XPlane2Blender 4.4.0.

What this proves:
- the prefill object is imported into the 'Prefill' collection, the
  collection is NOT excluded from the view layer, its meshes are
  shown as wireframe, and the file IS exported (before the fix the
  excluded collection made XP2B skip it: 0 files out);
- the unreferenced OBJ is imported anyway (flagged
  xplane_acf_unreferenced), and exported with its TEXTURE line and
  its ATTR_cockpit_hud intact (before the fix it was never imported,
  and a direct import lost ATTR_cockpit_hud);
- both re-exports keep the original geometry (triangle count and VT
  positions within 1e-4 m);
- with include_unreferenced=False the orphan is skipped but the
  prefill still roundtrips.
"""

import math
import os
import shutil
import sys
import tempfile
import traceback

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

bpy.ops.preferences.addon_enable(module="io_xplane2blender")
import xplane_obj_importer as addon  # noqa: E402

addon.register()
from xplane_obj_importer.parser import parse_xplane_obj  # noqa: E402

TMP = tempfile.mkdtemp(prefix="xp_fixb_test_")
OUT = tempfile.mkdtemp(prefix="xp_fixb_out_")
RESULTS = []

BODY_OBJ = """I
800
OBJ

POINT_COUNTS\t3\t0\t0\t3

VT\t0\t0\t0\t0\t0\t1\t0\t0
VT\t1\t0\t0\t0\t0\t1\t1\t0
VT\t0\t1\t0\t0\t0\t1\t0\t1

IDX\t0
IDX\t1
IDX\t2

TRIS\t0 3
"""

PREFILL_OBJ = """I
800
OBJ

GLOBAL_cockpit_lit
POINT_COUNTS\t3\t0\t0\t3

VT\t-0.36085317\t0.82208455\t2.9595864\t-0.82720518\t0.52181369\t-0.20842776\t0.625\t0.25
VT\t-0.38641375\t0.84229207\t3.1116219\t-0.82720518\t0.52181369\t-0.20842776\t0.625\t0.23999897
VT\t-0.48705897\t0.68408167\t3.1149702\t-0.82720518\t0.52181369\t-0.20842776\t0.5312289\t0.24035311

IDX\t0
IDX\t1
IDX\t2

TRIS\t0 3
"""

# Same shape as the F-14's F-14D_hud_image.obj: a 2-triangle HUD quad,
# panel texture, ATTR_cockpit_hud.
HUD_IMAGE_OBJ = """I
800
OBJ

GLOBAL_cockpit_lit
TEXTURE\t../../../cockpit_3D/-PANELS-/panel.png
GLOBAL_specular\t1
POINT_COUNTS\t6\t0\t0\t6

VT\t0.9999975\t2.6499722\t-2.2702632\t-0\t-0.0000006\t0.99999994\t0.99420232\t0.31036669
VT\t0.99999756\t0.26572287\t-2.2702646\t-0\t-0.0000006\t0.99999994\t0.99420232\t0.0024602953
VT\t-1.0000024\t0.26572287\t-2.2702646\t-0\t-0.0000006\t0.99999994\t0.7359187\t0.0024601761
VT\t-1.0000024\t2.6499722\t-2.2702632\t0\t-0.0000006\t1\t0.7359187\t0.31036657
VT\t0.9999975\t2.6499722\t-2.2702632\t0\t-0.0000006\t1\t0.99420232\t0.31036669
VT\t-1.0000024\t0.26572287\t-2.2702646\t0\t-0.0000006\t1\t0.7359187\t0.0024601761

IDX\t0
IDX\t1
IDX\t2
IDX\t3
IDX\t4
IDX\t5

\tATTR_cockpit_hud
\tTRIS\t0 6
"""

ACF_TEXT = """I
1100 Version
ACF

PROPERTIES_BEGIN
P _obja/count 2
P _obja/0/_v10_att_file_stl body.obj
P _obja/0/_obj_flags 0
P _obja/1/_v10_att_file_stl prefill.obj
P _obja/1/_obj_flags 289
PROPERTIES_END
"""


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
        print("PASS", name)
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, False, f"{exc}"))
        print("FAIL", name, "->", exc)
        traceback.print_exc()


def write(rel, text):
    path = os.path.join(TMP, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def wipe_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)


def find_layer_collection(name, layer_collection=None):
    layer_collection = layer_collection or bpy.context.view_layer.layer_collection
    if layer_collection.name == name:
        return layer_collection
    for child in layer_collection.children:
        found = find_layer_collection(name, child)
        if found is not None:
            return found
    return None


def vt_positions(path):
    """Sorted (x, y, z) tuples of the VT rows of an OBJ file."""
    positions = []
    with open(path, "r", errors="replace") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) >= 4 and parts[0] == "VT":
                positions.append(tuple(float(v) for v in parts[1:4]))
    return sorted(positions)


def assert_vt_close(original, exported, tol=1e-4):
    a = vt_positions(original)
    b = vt_positions(exported)
    assert len(a) == len(b), f"VT count {len(a)} != {len(b)}"
    for pa, pb in zip(a, b):
        for x, y in zip(pa, pb):
            assert abs(x - y) <= tol, f"VT {pa} != {pb}"


def build_aircraft():
    acf_path = write("Test.acf", ACF_TEXT)
    body_path = write("body.obj", BODY_OBJ)
    prefill_path = write("prefill.obj", PREFILL_OBJ)
    hud_path = write("hud_image.obj", HUD_IMAGE_OBJ)
    return acf_path, body_path, prefill_path, hud_path


def export_all(outdir):
    os.makedirs(outdir, exist_ok=True)
    bpy.ops.export.xplane_obj(
        filepath=os.path.join(outdir, "out.obj"),
        only_selected_roots=False,
    )
    return {f for f in os.listdir(outdir)
            if os.path.isfile(os.path.join(outdir, f))}


def test_prefill_and_orphan_export():
    acf_path, body_path, prefill_path, hud_path = build_aircraft()
    wipe_scene()
    res = bpy.ops.import_scene.xplane_acf(filepath=acf_path)
    assert res == {"FINISHED"}, res

    # Prefill: imported, in the Prefill collection, NOT excluded.
    prefill_coll = bpy.data.collections.get("Prefill")
    assert prefill_coll is not None, "no Prefill collection"
    layer = find_layer_collection("Prefill")
    assert layer is not None, "no Prefill layer collection"
    assert layer.exclude is False, "Prefill collection is view-layer-excluded"
    prefill_meshes = [o for o in bpy.data.objects
                      if o.type == "MESH" and "prefill" in o.name]
    assert len(prefill_meshes) == 1, [o.name for o in prefill_meshes]
    assert prefill_meshes[0].display_type == "WIRE", \
        prefill_meshes[0].display_type
    assert prefill_meshes[0].visible_get(), "prefill root not visible"

    # Orphan HUD quad: imported anyway, flagged as unreferenced.
    hud_coll = bpy.data.collections.get("hud_image.obj")
    assert hud_coll is not None, "unreferenced hud_image.obj not imported"
    assert hud_coll.get("xplane_acf_unreferenced") is True
    hud_meshes = [o for o in hud_coll.objects if o.type == "MESH"]
    assert len(hud_meshes) == 1, [o.name for o in hud_meshes]
    mat = hud_meshes[0].material_slots[0].material
    assert mat is not None
    assert mat.get("xplane_cockpit_hud") is True, \
        "cockpit_hud marker missing on the HUD material"

    exported = export_all(os.path.join(OUT, "out_on"))
    assert "prefill.obj" in exported, sorted(exported)
    assert "hud_image.obj" in exported, sorted(exported)
    assert "body.obj" in exported, sorted(exported)

    # Prefill geometry roundtrips.
    parsed = parse_xplane_obj(os.path.join(OUT, "out_on", "prefill.obj"))
    assert parsed.emitted_triangles == 1, parsed.emitted_triangles
    assert_vt_close(prefill_path, os.path.join(OUT, "out_on", "prefill.obj"))

    # HUD quad: texture + ATTR_cockpit_hud + geometry roundtrip.
    hud_out = os.path.join(OUT, "out_on", "hud_image.obj")
    with open(hud_out, "r", errors="replace") as handle:
        hud_text = handle.read()
    assert "ATTR_cockpit_hud" in hud_text, hud_text
    assert "TEXTURE\t../../../cockpit_3D/-PANELS-/panel.png" in hud_text
    parsed = parse_xplane_obj(hud_out)
    assert parsed.emitted_triangles == 2, parsed.emitted_triangles
    assert_vt_close(hud_path, hud_out)


def test_unreferenced_off_skips_orphan():
    acf_path, _body, prefill_path, _hud = build_aircraft()
    wipe_scene()
    res = bpy.ops.import_scene.xplane_acf(
        filepath=acf_path, include_unreferenced=False)
    assert res == {"FINISHED"}, res
    assert not any("hud_image" in o.name for o in bpy.data.objects), \
        "orphan imported with include_unreferenced=False"
    assert any("prefill" in o.name for o in bpy.data.objects), \
        "prefill missing with include_unreferenced=False"
    exported = export_all(os.path.join(OUT, "out_off"))
    assert "prefill.obj" in exported, sorted(exported)
    assert "hud_image.obj" not in exported, sorted(exported)
    parsed = parse_xplane_obj(os.path.join(OUT, "out_off", "prefill.obj"))
    assert parsed.emitted_triangles == 1, parsed.emitted_triangles
    assert_vt_close(prefill_path,
                    os.path.join(OUT, "out_off", "prefill.obj"))


check("prefill_and_orphan_export", test_prefill_and_orphan_export)
check("unreferenced_off_skips_orphan", test_unreferenced_off_skips_orphan)

print(f"FIX-B: {sum(1 for _, ok, _ in RESULTS if ok)}/{len(RESULTS)} passed")
for name, ok, err in RESULTS:
    if not ok:
        print("FAILED:", name, err)
if any(not ok for _, ok, _ in RESULTS):
    raise SystemExit(1)
