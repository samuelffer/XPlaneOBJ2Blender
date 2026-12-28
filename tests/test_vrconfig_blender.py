"""Blender-side tests for the _vrconfig.txt read (0.13.0).

Run via the harness, one XP2B version at a time:
    run_with_xp2b.sh <4.4.0|4.5.0> tests/test_vrconfig_blender.py

Covers DESIGN-vrconfig.md §9.1 T-syn-7..T-syn-9 (synthetic .acf +
vrconfig) and §9.2 T-real-1..T-real-3 (the real staged H145 and
Level Up 737 files; skipped when the staging is absent).  T-real-4
(export byte-identical) lives in lights/vrconfig_export_013.py — it
needs the 0.12.2 reference tree as a second process.

The script follows the tests/test_blender_import.py harness shape
(check() + RESULTS + sys.exit).
"""

import contextlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import traceback

import bpy
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

bpy.ops.preferences.addon_enable(module="io_xplane2blender")
import xplane_obj_importer as addon  # noqa: E402

addon.register()

AIRCRAFT_DIR = os.path.join(ROOT, "..", "aircraft")
# 0.14.0: the H145 / Level Up 737 staging lives in the 0.13 tree; the
# XP12 Laminar staging lives here (0.14/aircraft).  Real-file tests try
# the 0.14 staging first, then the 0.13 staging, and skip when neither
# has the file.
LEGACY_AIRCRAFT_DIR = "/home/hatch/workspace/xplane-0.13/aircraft"


def _staged(*rel):
    override = os.environ.get("XP_" + rel[0].upper() + "_DIR")
    if override:
        candidate = os.path.join(override, *rel[1:])
        if os.path.isfile(candidate):
            return candidate
    if os.environ.get("XP12_AIRCRAFT") and rel[0] == "b738":
        path = os.path.join(os.environ["XP12_AIRCRAFT"], "Boeing 737-800", *rel[1:])
        if os.path.isfile(path):
            return path
    for base in (AIRCRAFT_DIR, LEGACY_AIRCRAFT_DIR):
        path = os.path.join(base, *rel)
        if os.path.isfile(path):
            return path
    return None


H145_ACF = _staged("h145", "H145.acf")
LU737_ACF = _staged("lu737", "737_80NG.acf")
XP12_B738_ACF = _staged("b738", "b738.acf")
XP12_B738_VR = _staged("b738", "b738_vrconfig.txt")

TMP = tempfile.mkdtemp(prefix="xp_vrconfig_test_")
from unittest import SkipTest

RESULTS = []
SKIPPED = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
        print("PASS", name)
    except SkipTest as exc:
        SKIPPED.append(name)
        print("SKIP", name, exc)
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, False, f"{exc}"))
        print("FAIL", name, "->", exc)
        traceback.print_exc()


def write(rel, text, encoding="utf-8"):
    path = os.path.join(TMP, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(text.encode(encoding))
    return path


def clear_scene():
    # Same manual wipe as tests/test_blender_import.py: read_factory_settings
    # segfaults in this headless environment once the add-ons are registered.
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.images,
                  bpy.data.actions, bpy.data.cameras):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def tiny_obj(manip=None):
    """One triangle, optionally under a manipulator."""
    text = ("I\n800\nOBJ\n"
            "VT 0 0 0 1 0 0 0 0\n"
            "VT 1 0 0 1 0 0 1 0\n"
            "VT 0 1 0 1 0 0 0 1\n"
            "IDX10 0 1 2\n")
    if manip:
        text += manip + "\n"
    text += "TRIS 0 3\n"
    return text


def acf_text(slots, cg=None):
    text = ("I\n1100 Version\nACF\n\nPROPERTIES_BEGIN\n")
    if cg is not None:
        text += f"P acf/_cgY {cg[0]}\nP acf/_cgZ {cg[1]}\n"
    text += f"P _obja/count {len(slots)}\n"
    for i, (path, flags) in enumerate(slots):
        text += (f"P _obja/{i}/_v10_att_file_stl {path}\n"
                 f"P _obja/{i}/_obj_flags {flags}\n"
                 f"P _obja/{i}/_v10_att_x_acf_prt_ref 0.0\n"
                 f"P _obja/{i}/_v10_att_y_acf_prt_ref 0.0\n"
                 f"P _obja/{i}/_v10_att_z_acf_prt_ref 0.0\n")
    text += "PROPERTIES_END\n"
    return text


def assert_close_vec(actual, expected, tol=1e-6):
    actual = Vector(actual)
    expected = Vector(expected)
    assert (actual - expected).length < tol, \
        f"expected {tuple(expected)}, got {tuple(actual)}"


def import_acf(path, **kwargs):
    """Run the .acf operator, capturing its printed report."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = bpy.ops.import_scene.xplane_acf(filepath=path, **kwargs)
    assert result == {"FINISHED"}, f"operator returned {result}"
    return buf.getvalue()


def import_obj(path, **kwargs):
    """Run the single-OBJ operator, capturing its printed report."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = bpy.ops.import_scene.xplane_obj(filepath=path, **kwargs)
    assert result == {"FINISHED"}, f"operator returned {result}"
    return buf.getvalue()


def no_vrconfig_anywhere():
    """No vrconfig collection and no xplane_vrconfig_* property survives."""
    assert bpy.data.collections.get("Syn_vrconfig.txt") is None
    for coll in bpy.data.collections:
        for key in coll.keys():
            assert not key.startswith("xplane_vrconfig"), \
                f"collection {coll.name} still carries {key}"
    for obj in bpy.data.objects:
        for key in obj.keys():
            assert not key.startswith("xplane_vrconfig"), \
                f"object {obj.name} still carries {key}"


# 0.14.0: the vrconfig option (default ON) on both operators.


def vrconfig_collection(stem):
    name = stem + "_vrconfig.txt"
    coll = bpy.data.collections.get(name)
    assert coll is not None, f"no vrconfig collection {name!r}"
    return coll


def props(coll):
    return {key: coll.get(key) for key in
            ("xplane_vrconfig_source", "xplane_vrconfig_text",
             "xplane_vrconfig_origin", "xplane_vrconfig_hotspots",
             "xplane_vrconfig_manips", "xplane_vrconfig_unresolved",
             "xplane_vrconfig_unknown")}


# ---------------------------------------------------------------------------
# Synthetic (T-syn-7/8/9)
# ---------------------------------------------------------------------------

SYN_VR = """A
1100
VRCONFIG

BEGIN_TELEPORT_HOTSPOT SITTING Pilot's Seat
\tAABB -0.5 0.0 -3.0 0.5 2.0 -1.0
\tPRESET_XYZ 0.5 1.0 -2.0
\tPRESET_PSI 90.0
\tPRESET_THE 0.0
\tPRESET_PHI 0.0
END_TELEPORT_HOTSPOT

BEGIN_TELEPORT_HOTSPOT STANDING Observer
\tAABB 0.0 0.0 -1.0 1.0 2.0 1.0
\tPRESET_XYZ 0.0 0.0 0.0
\tPRESET_PSI 0.0
\tPRESET_THE 0.0
\tPRESET_PHI 0.0
END_TELEPORT_HOTSPOT

BEGIN_MANIP command_knob sim/test/knob_up sim/test/knob_dn
\tDEG_PER_ACTION 5
END_MANIP

BEGIN_MANIP command_knob sim/test/gone_up sim/test/gone_dn
\tDEG_PER_ACTION 5
END_MANIP
"""


def _synthetic_aircraft(with_vrconfig=True, vr_text=SYN_VR, cg=(0.0, 10.0)):
    """A two-OBJ aircraft in TMP; returns (acf_path, vr_path_or_None)."""
    d = os.path.join(TMP, "syn_aircraft")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    with open(os.path.join(d, "cockpit.obj"), "w") as handle:
        handle.write(tiny_obj(
            "ATTR_manip_command_knob hand sim/test/knob_up "
            "sim/test/knob_dn Knob"))
    with open(os.path.join(d, "plain.obj"), "w") as handle:
        handle.write(tiny_obj())
    acf_path = os.path.join(d, "Syn.acf")
    with open(acf_path, "w") as handle:
        handle.write(acf_text([("cockpit.obj", 4109), ("plain.obj", 0)],
                              cg=cg))
    vr_path = None
    if with_vrconfig:
        vr_path = os.path.join(d, "Syn_vrconfig.txt")
        with open(vr_path, "w", encoding="utf-8", newline="") as handle:
            handle.write(vr_text)
    return acf_path, vr_path


def test_static_model_skips_vr():
    acf_path, _ = _synthetic_aircraft()
    for op, path in ((import_acf, acf_path),
                     (import_obj, os.path.join(os.path.dirname(acf_path), "cockpit.obj"))):
        clear_scene()
        op(path, automatic_identification=False, import_vrconfig=True)
        no_vrconfig_anywhere()
        assert bpy.context.scene.objects and all(o.type == "MESH" for o in bpy.context.scene.objects)


def test_syn_vrconfig_build():
    # T-syn-7: sibling collection, camera/box placement, stored props,
    # report line, re-import replaces the collection.
    acf_path, vr_path = _synthetic_aircraft()
    clear_scene()
    report = import_acf(acf_path)
    coll = vrconfig_collection("Syn")
    # Sibling of the aircraft collection, not under it.
    assert coll.name not in [c.name for c in
                             bpy.data.collections["Syn"].children], \
        "vrconfig collection must be a sibling, not a child"
    assert coll in list(bpy.context.scene.collection.children), \
        "vrconfig collection must be a child of the scene collection"
    assert coll.color_tag == "COLOR_05", coll.color_tag
    stored = props(coll)
    assert stored["xplane_vrconfig_source"] == os.path.abspath(vr_path)
    assert stored["xplane_vrconfig_text"] == SYN_VR
    origin = json.loads(stored["xplane_vrconfig_origin"])
    assert origin["kind"] == "cg", origin
    # CG (0, 0, 10 ft) = 3.048 m.
    assert abs(origin["offset"][2] - 3.048) < 1e-9, origin
    hotspots = json.loads(stored["xplane_vrconfig_hotspots"])
    assert len(hotspots) == 2, hotspots
    pilot, observer = hotspots
    assert pilot["name"] == "Pilot's Seat" and pilot["kind"] == "SITTING"
    assert observer["name"] == "Observer" and observer["kind"] == "STANDING"
    # Pilot's Seat: PRESET (0.5, 1.0, -2.0) + CG 3.048 m on Z
    #   -> aircraft (0.5, 1.0, 1.048) -> Blender (0.5, -1.048, 1.0).
    cam = bpy.data.objects[pilot["camera"]]
    assert cam.type == "CAMERA", cam.type
    assert_close_vec(cam.location, (0.5, -1.048, 1.0))
    assert abs(cam.data.lens - 18.0) < 1e-9
    # PSI 90: the camera looks toward the right wing (Blender +X).
    fwd = cam.matrix_world.to_quaternion() @ Vector((0.0, 0.0, -1.0))
    assert (fwd - Vector((1.0, 0.0, 0.0))).length < 1e-6, tuple(fwd)
    assert cam["xplane_vr_hotspot"] == "Pilot's Seat"
    assert list(cam["xplane_vr_xyz"]) == [0.5, 1.0, -2.0]
    assert list(cam["xplane_vr_angles"]) == [90.0, 0.0, 0.0]
    # AABB box: size (1.0, 2.0, 2.0) xp, centre (0, 1.0, -2.0) xp
    #   -> Blender centre (0, -1.048, 1.0), dims (1.0, 2.0, 2.0).
    box = bpy.data.objects[pilot["box"]]
    assert box.type == "MESH" and box.display_type == "WIRE", box.type
    assert_close_vec(box.location, (0.0, -1.048, 1.0))
    dims = box.dimensions
    assert abs(dims.x - 1.0) < 1e-6 and abs(dims.y - 2.0) < 1e-6 \
        and abs(dims.z - 2.0) < 1e-6, tuple(dims)
    # STANDING eye = feet + 1.70 m: (0, 1.7, 3.048) -> Blender (0, -3.048, 1.7).
    cam2 = bpy.data.objects[observer["camera"]]
    assert_close_vec(cam2.location, (0.0, -3.048, 1.7))
    # Manip blocks: one resolves to the cockpit root, one is unresolved.
    manips = json.loads(stored["xplane_vrconfig_manips"])
    assert len(manips) == 2, manips
    assert manips[0]["objects"], manips[0]
    assert manips[0]["params"]["deg_per_action"] == 5
    unresolved = json.loads(stored["xplane_vrconfig_unresolved"])
    assert unresolved == [{"type": "command_knob", "a": "sim/test/gone_up",
                           "b": "sim/test/gone_dn"}], unresolved
    assert json.loads(stored["xplane_vrconfig_unknown"]) == []
    # The resolved root is tagged.
    root = bpy.data.objects[manips[0]["objects"][0]]
    tags = json.loads(root.get("xplane_vr_manips", "[]"))
    assert "command_knob sim/test/knob_up" in tags, tags
    # Report line names the file and the counts.
    assert "Syn_vrconfig.txt: 2 hotspot(s), 2 manipulator block(s), " \
        "1 unresolved, origin cg" in report, report
    assert "1 unresolved" in report and "sim/test/gone_up" in report, report
    # Re-import replaces the collection instead of stacking a second one.
    import_acf(acf_path)
    matches = [c for c in bpy.data.collections
               if c.name == "Syn_vrconfig.txt"]
    assert len(matches) == 1, [c.name for c in matches]
    cams = [o for o in bpy.data.objects
            if o.type == "CAMERA" and o.get("xplane_vr_hotspot")]
    assert len(cams) == 2, [o.name for o in cams]


def test_syn_no_vrconfig():
    # T-syn-8: no file -> no collection, no report line, no warning.
    acf_path, _ = _synthetic_aircraft(with_vrconfig=False)
    clear_scene()
    report = import_acf(acf_path)
    assert bpy.data.collections.get("Syn_vrconfig.txt") is None
    assert "vrconfig" not in report.lower(), report


def test_syn_all_manips_unresolved():
    # T-syn-9: manips matching nothing land in unresolved; import finishes.
    vr_text = ("A\n1100\nVRCONFIG\n\n"
               "BEGIN_MANIP command_knob sim/nope/up sim/nope/dn\n"
               "\tDEG_PER_ACTION 5\n"
               "END_MANIP\n")
    acf_path, _ = _synthetic_aircraft(vr_text=vr_text)
    clear_scene()
    report = import_acf(acf_path)
    coll = vrconfig_collection("Syn")
    stored = props(coll)
    unresolved = json.loads(stored["xplane_vrconfig_unresolved"])
    assert len(unresolved) == 1, unresolved
    assert "WARNING vrconfig unresolved manipulator(s) (1)" in report, report
    assert len(bpy.data.collections["Syn"].children) >= 1  # aircraft imported


def test_syn_header_only_and_unreadable():
    # E2: header-only file is valid (0/0).  E3: wrong header warns and
    # keeps "vrconfig (unreadable)" in the ignored list.
    acf_path, _ = _synthetic_aircraft(vr_text="A\n1100\nVRCONFIG\n")
    clear_scene()
    report = import_acf(acf_path)
    coll = vrconfig_collection("Syn")
    assert json.loads(props(coll)["xplane_vrconfig_hotspots"]) == []
    assert "Syn_vrconfig.txt: 0 hotspot(s), 0 manipulator block(s)" in report
    acf_path, _ = _synthetic_aircraft(vr_text="not a vrconfig file\n")
    clear_scene()
    report = import_acf(acf_path)
    assert bpy.data.collections.get("Syn_vrconfig.txt") is None
    assert "vrconfig (unreadable)" in report, report
    assert "could not be read" in report or "header is not" in report, report


def test_syn_placement_off_note():
    # E17: placement off -> the placement note, hotspots unmoved.
    acf_path, _ = _synthetic_aircraft()
    clear_scene()
    report = import_acf(acf_path, place_by_acf_offsets=False)
    assert "vrconfig hotspots are in the aircraft frame" in report, report
    coll = vrconfig_collection("Syn")
    hotspots = json.loads(props(coll)["xplane_vrconfig_hotspots"])
    cam = bpy.data.objects[hotspots[0]["camera"]]
    assert_close_vec(cam.location, (0.5, -1.048, 1.0))


def test_acf_vrconfig_off_skips():
    # 0.14.0: import_vrconfig=False skips the vrconfig import entirely
    # on the .acf path — no sibling collection, no xplane_vrconfig_*
    # properties, no report line.
    acf_path, _ = _synthetic_aircraft()
    clear_scene()
    report = import_acf(acf_path, import_vrconfig=False)
    assert bpy.data.collections.get("Syn_vrconfig.txt") is None
    assert "vrconfig" not in report.lower(), report
    for coll in bpy.data.collections:
        for key in coll.keys():
            assert not key.startswith("xplane_vrconfig"), \
                f"collection {coll.name} still carries {key}"


def test_single_obj_vrconfig_on():
    # 0.14.0: a single OBJ next to a _vrconfig.txt imports it (default
    # ON) — the file is found in the aircraft folder, the manip block
    # resolves against this OBJ's own manipulators, and the origin is
    # the CG rule with no .acf (offset 0).
    acf_path, vr_path = _synthetic_aircraft()
    obj_path = os.path.join(os.path.dirname(acf_path), "cockpit.obj")
    clear_scene()
    report = import_obj(obj_path)
    coll = vrconfig_collection("Syn")
    stored = props(coll)
    assert stored["xplane_vrconfig_source"] == os.path.abspath(vr_path)
    origin = json.loads(stored["xplane_vrconfig_origin"])
    assert origin["kind"] == "cg", origin
    assert origin["offset"] == [0.0, 0.0, 0.0], origin
    hotspots = json.loads(stored["xplane_vrconfig_hotspots"])
    assert len(hotspots) == 2, hotspots
    pilot = hotspots[0]
    # PRESET (0.5, 1.0, -2.0), no CG offset -> Blender (0.5, 2.0, 1.0).
    cam = bpy.data.objects[pilot["camera"]]
    assert_close_vec(cam.location, (0.5, 2.0, 1.0))
    manips = json.loads(stored["xplane_vrconfig_manips"])
    assert len(manips) == 2, manips
    assert manips[0]["objects"], manips[0]
    unresolved = json.loads(stored["xplane_vrconfig_unresolved"])
    assert len(unresolved) == 1, unresolved
    assert "Syn_vrconfig.txt: 2 hotspot(s), 2 manipulator block(s)" in report
    # The resolved root is tagged.
    root = bpy.data.objects[manips[0]["objects"][0]]
    tags = json.loads(root.get("xplane_vr_manips", "[]"))
    assert "command_knob sim/test/knob_up" in tags, tags


def test_single_obj_vrconfig_off():
    # 0.14.0: import_vrconfig=False on the single-OBJ path skips it.
    acf_path, _ = _synthetic_aircraft()
    obj_path = os.path.join(os.path.dirname(acf_path), "cockpit.obj")
    clear_scene()
    report = import_obj(obj_path, import_vrconfig=False)
    assert bpy.data.collections.get("Syn_vrconfig.txt") is None
    assert "vrconfig" not in report.lower(), report
    no_vrconfig_anywhere()


def test_single_obj_no_vrconfig():
    # 0.14.0: a single OBJ with no _vrconfig.txt nearby — the option has
    # no effect, no collection, no error.
    acf_path, _ = _synthetic_aircraft(with_vrconfig=False)
    obj_path = os.path.join(os.path.dirname(acf_path), "cockpit.obj")
    clear_scene()
    report = import_obj(obj_path)
    assert bpy.data.collections.get("Syn_vrconfig.txt") is None
    assert "vrconfig" not in report.lower(), report


# ---------------------------------------------------------------------------
# Real files (T-real-1/2/3)
# ---------------------------------------------------------------------------

def test_real_h145():
    if not (H145_ACF and
            _staged("h145", "H145_vrconfig.txt")):
        raise SkipTest("test_real_h145 (staging absent)")
    clear_scene()
    report = import_acf(H145_ACF)
    coll = vrconfig_collection("H145")
    stored = props(coll)
    hotspots = json.loads(stored["xplane_vrconfig_hotspots"])
    manips = json.loads(stored["xplane_vrconfig_manips"])
    assert len(hotspots) == 2, len(hotspots)
    assert len(manips) == 34, len(manips)
    origin = json.loads(stored["xplane_vrconfig_origin"])
    assert origin["kind"] == "cg", origin
    # T-real-1: Pilot's Seat camera at Blender (0.39, -1.3557, 0.0128).
    pilot = hotspots[0]
    assert pilot["name"] == "Pilot's Seat", pilot
    cam = bpy.data.objects[pilot["camera"]]
    assert abs(cam.location.x - 0.39) < 1e-4, tuple(cam.location)
    assert abs(cam.location.y - (-1.3557)) < 1e-4, tuple(cam.location)
    assert abs(cam.location.z - 0.0128) < 1e-4, tuple(cam.location)
    # The AABB box takes the same origin offset: centre (0.39, 0.095,
    # -2.6) + CG (0, -0.4572, 3.8557) -> Blender (0.39, -1.2557, -0.3622).
    box = bpy.data.objects[pilot["box"]]
    assert abs(box.location.x - 0.39) < 1e-4, tuple(box.location)
    assert abs(box.location.y - (-1.2557)) < 1e-4, tuple(box.location)
    assert abs(box.location.z - (-0.3622)) < 1e-4, tuple(box.location)
    # CoPilot hotspot imports despite the -2.8. AABB (warning kept, no box).
    copilot = hotspots[1]
    assert copilot["aabb"] is None, copilot
    assert copilot["box"] is None, copilot
    assert copilot["camera"] is not None
    assert "H145_vrconfig.txt: 2 hotspot(s), 34 manipulator block(s)" in report
    print("H145 unresolved:",
          json.loads(stored["xplane_vrconfig_unresolved"]))
    print("H145 warnings:", report.split("vrconfig warnings")[-1][:400]
          if "vrconfig warnings" in report else "(none in report)")
    # Full text round-trips verbatim.
    raw = open(_staged("h145", "H145_vrconfig.txt"),
               "rb").read().decode("utf-8")
    assert stored["xplane_vrconfig_text"] == raw


def test_real_xp12_b738():
    # 0.14.0: a real XP12 vrconfig (staged Laminar B738) imports on the
    # .acf path: 2 hotspots, 52 manipulator blocks.  Only 12 of the
    # .acf's OBJs are staged, so missing files are expected — the
    # vrconfig step still runs.
    if not (XP12_B738_ACF and XP12_B738_VR):
        raise SkipTest("test_real_xp12_b738 (staging absent)")
    clear_scene()
    report = import_acf(XP12_B738_ACF)
    coll = vrconfig_collection("b738")
    stored = props(coll)
    assert stored["xplane_vrconfig_source"] == os.path.abspath(XP12_B738_VR)
    hotspots = json.loads(stored["xplane_vrconfig_hotspots"])
    manips = json.loads(stored["xplane_vrconfig_manips"])
    assert len(hotspots) == 2, len(hotspots)
    assert len(manips) == 52, len(manips)
    origin = json.loads(stored["xplane_vrconfig_origin"])
    assert origin["kind"] == "cg", origin
    pilot = hotspots[0]
    assert pilot["name"] == "Pilot's Seat", pilot
    assert "b738_vrconfig.txt: 2 hotspot(s), 52 manipulator block(s)" in report
    raw = open(XP12_B738_VR, "rb").read().decode("utf-8")
    assert stored["xplane_vrconfig_text"] == raw


def test_real_737_80ng():
    if not (LU737_ACF and
            _staged("lu737", "737_80NG_vrconfig.txt")):
        raise SkipTest("test_real_737_80ng (staging absent)")
    clear_scene()
    report = import_acf(LU737_ACF)
    coll = vrconfig_collection("737_80NG")
    stored = props(coll)
    hotspots = json.loads(stored["xplane_vrconfig_hotspots"])
    manips = json.loads(stored["xplane_vrconfig_manips"])
    assert len(hotspots) == 2, len(hotspots)
    assert len(manips) == 75, len(manips)
    # CRLF preserved in the stored text; commented-out blocks skipped.
    assert "\r\n" in stored["xplane_vrconfig_text"]
    raw = open(_staged("lu737", "737_80NG_vrconfig.txt"),
               "rb").read().decode("utf-8")
    assert stored["xplane_vrconfig_text"] == raw
    yokes = [m for m in manips if m["params"]["yoke"]]
    assert len(yokes) == 1, len(yokes)
    assert yokes[0]["params"]["yoke"].startswith("YOKE_MANIP_ROTATE")
    assert "737_80NG_vrconfig.txt: 2 hotspot(s), 75 manipulator block(s)" \
        in report
    print("737_80NG unresolved:",
          json.loads(stored["xplane_vrconfig_unresolved"]))


def test_real_blend_roundtrip():
    # T-real-3: the 11,397-byte stored text survives a .blend save/load.
    if not LU737_ACF:
        raise SkipTest("test_real_blend_roundtrip (staging absent)")
    clear_scene()
    import_acf(LU737_ACF)
    coll = vrconfig_collection("737_80NG")
    before = coll["xplane_vrconfig_text"]
    assert len(before) == 11397, len(before)
    blend_path = os.path.join(TMP, "vrconfig_roundtrip.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    coll2 = bpy.data.collections.get("737_80NG_vrconfig.txt")
    assert coll2 is not None, "vrconfig collection lost on .blend reload"
    after = coll2.get("xplane_vrconfig_text")
    assert after == before, "stored vrconfig text changed on save/load"
    assert len(after) == 11397


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

try:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            check(name, fn)
finally:
    addon.unregister()
    shutil.rmtree(TMP, ignore_errors=True)

print("SKIPPED CASES", len(SKIPPED), SKIPPED)
failed = [r for r in RESULTS if not r[1]]
print("\n==== vrconfig Blender tests: %d passed, %d failed ===="
      % (len(RESULTS) - len(failed), len(failed)))
for name, ok, msg in failed:
    print("  FAILED:", name, msg)
sys.exit(1 if failed else 0)
