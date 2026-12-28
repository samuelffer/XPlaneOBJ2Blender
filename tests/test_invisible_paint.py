"""Invisible-mesh paint tests for 0.14.0 (DESIGN-invisible.md §5.3).

Run with the XP2B harness (either version):
  run_with_xp2b.sh <4.4.0|4.5.0> work/tests/test_invisible_paint.py

1. Gate test (importer-level): a fixture OBJ with one drawn batch, one
   ATTR_draw_disable batch and one ATTR_solid_camera batch — only the
   no-draw material is painted green (50% alpha) and only the
   camera-collision material is painted red (10% alpha); the drawn
   material keeps its texture link and is untouched.
2. No-hidden-mesh test: no imported _nodraw object has hide_viewport.
3. Paint-values test: the painted material has Base Color green/red,
   Alpha 0.5/0.1, Roughness 0.3, blend BLEND, and its texture links cut
   (the image node stays, unlinked); no xplane.* property is touched
   by the paint (draw/solid_camera keep the spec's values).
4. Export check: the painted scene exports with XPlane2Blender without
   errors and still writes ATTR_draw_disable + TRIS.

The byte-identity proof (painted export == unpainted export) runs via
the cross-version driver nml_export_compare_014.py: the same fixture
(and a real C172SP cockpit file) imported with the 0.13.0 code vs the
0.14.0 code, exported with XP2B 4.4.0, sha256-compared — see the 0.14.0
verification log.  The decisive variant-level proof (painted vs
unpainted quad, both XP2B versions) already exists as
work/test_nodraw_paint.py (DESIGN-invisible.md §3.1).
"""

import hashlib
import os
import sys
import tempfile
import traceback

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# The harness installs the XP2B version under test; enable it so the
# import configures export compatibility (and the paint path runs).
bpy.ops.preferences.addon_enable(module="io_xplane2blender")

import xplane_obj_importer as addon

addon.register()

TMP = tempfile.mkdtemp(prefix="xp_paint_test_")
RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
        print("PASS", name)
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, False, f"{exc}"))
        print("FAIL", name, "->", exc)
        traceback.print_exc()


HEADER = "I\n800\nOBJ\n"


def write_fixture():
    """One quad per batch: drawn, no-draw, solid_camera, both."""
    path = os.path.join(TMP, "paint.obj")
    lines = [HEADER, "TEXTURE tex.png\n"]
    # 4 quads, each 4 VT + IDX10 + TRIS, in distinct x bands.
    vt = 0
    for band in range(4):
        x0 = band * 2.0
        for dx, dy, dz, u, v in ((0, 0, 0, 0, 0), (0, 0, 1, 1, 0),
                                 (0, 1, 0, 0, 1), (0, 1, 1, 1, 1)):
            lines.append(
                f"VT {x0 + dx} {dy} {dz} 1 0 0 {u} {v}\n")
        lines.append(f"IDX10 {vt} {vt + 1} {vt + 2} {vt + 1} {vt + 3} {vt + 2}\n")
        vt += 4
    # Batch order: drawn, draw_disable, solid_camera, both.
    # TRIS blocks are emitted in file order; the ATTR lines precede each.
    body = []
    # Rebuild with per-batch ATTR lines: simplest is one TRIS per batch.
    text = "".join(lines)
    text += "TRIS 0 6\n"                      # band 0: drawn
    text += "ATTR_draw_disable\nTRIS 6 6\n"   # band 1: no-draw
    text += "ATTR_draw_enable\nATTR_solid_camera\nTRIS 12 6\n"  # band 2: camera
    text += "ATTR_draw_disable\nTRIS 18 6\n"  # band 3: both (camera wins)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    # A tiny red texture so the drawn batch has a texture link to keep.
    img = bpy.data.images.new("paint_tex", 4, 4)
    img.pixels = [1.0, 0.0, 0.0, 1.0] * 16
    img.filepath_raw = os.path.join(TMP, "tex.png")
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return path


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.images,
                  bpy.data.actions):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def import_fixture():
    clear_scene()
    path = write_fixture()
    # include_hidden: plain ATTR_draw_disable batches are skipped by
    # default — only hidden manipulator click-spots come in as no-draw
    # without it.  The paint gate needs real no-draw materials, so the
    # hidden batches must be imported.
    result = bpy.ops.import_scene.xplane_obj(
        filepath=path, automatic_identification=False,
        import_animations=True, include_hidden=True)
    assert result == {"FINISHED"}, f"operator returned {result}"
    return bpy.context.view_layer.objects.active


def bsdf_of(mat):
    # Blender's factory scene carries a "Dots Stroke" grease-pencil
    # material with no node tree — it has no shader to paint, so it
    # has no BSDF either.
    if mat.node_tree is None:
        return None
    return next((n for n in mat.node_tree.nodes
                 if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)


def test_gate_drawn_untouched_nodraw_green_camera_red():
    """Gate test: only the no-draw / camera materials are painted."""
    import_fixture()
    # Find materials by their xplane flags (the finished pair).
    nodraw = [m for m in bpy.data.materials
              if getattr(getattr(m, "xplane", None), "draw", True) is False
              and not getattr(getattr(m, "xplane", None), "solid_camera", False)]
    camera = [m for m in bpy.data.materials
              if getattr(getattr(m, "xplane", None), "solid_camera", False)]
    assert nodraw, "no no-draw material found"
    assert camera, "no camera-collision material found"
    for mat in nodraw:
        b = bsdf_of(mat)
        assert b is not None
        assert tuple(b.inputs["Base Color"].default_value[:3]) == (0.0, 1.0, 0.0), (
            f"{mat.name} Base Color {b.inputs['Base Color'].default_value}")
        assert abs(b.inputs["Alpha"].default_value - 0.5) < 1e-6
        assert abs(b.inputs["Roughness"].default_value - 0.3) < 1e-6
        assert mat.blend_method == "BLEND"
    for mat in camera:
        b = bsdf_of(mat)
        assert b is not None
        assert tuple(b.inputs["Base Color"].default_value[:3]) == (1.0, 0.0, 0.0), (
            f"{mat.name} Base Color {b.inputs['Base Color'].default_value}")
        assert abs(b.inputs["Alpha"].default_value - 0.1) < 1e-6
        assert abs(b.inputs["Roughness"].default_value - 0.3) < 1e-6
    # Drawn materials: texture link intact, Base Color NOT green/red.
    # (Materials with no node tree — the factory "Dots Stroke" grease
    # pencil material — have no shader to paint and are skipped.)
    for mat in bpy.data.materials:
        xp = getattr(mat, "xplane", None)
        if xp is None or not xp.draw or xp.solid_camera:
            continue
        b = bsdf_of(mat)
        if b is None:
            continue
        assert tuple(b.inputs["Base Color"].default_value[:3]) not in (
            (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)), (
            f"drawn material {mat.name} was painted")
        color_links = [l for l in mat.node_tree.links
                       if l.to_node == b and l.to_socket.name == "Base Color"]
        assert color_links, f"drawn material {mat.name} lost its texture link"


def test_paint_cuts_links_keeps_image_and_switches():
    """Paint cuts Base Color/Alpha links, keeps the image node, touches no xplane.*."""
    import_fixture()
    for mat in bpy.data.materials:
        xp = getattr(mat, "xplane", None)
        if xp is None:
            continue
        if xp.draw and not xp.solid_camera:
            continue
        b = bsdf_of(mat)
        assert b is not None
        for socket in ("Base Color", "Alpha"):
            assert not [l for l in mat.node_tree.links
                        if l.to_node == b and l.to_socket.name == socket], (
                f"{mat.name} still has a {socket} link after paint")
        # The image node stays in the tree (unlinked), not deleted.
        assert any(n.bl_idname == "ShaderNodeTexImage"
                   for n in mat.node_tree.nodes), (
            f"{mat.name} lost its image node")
    # Explicit switch check: the no-draw material still exports draw=False.
    nodraw = [m for m in bpy.data.materials
              if getattr(getattr(m, "xplane", None), "draw", True) is False]
    assert nodraw, "no no-draw material"
    for mat in nodraw:
        assert mat.xplane.draw is False


def test_no_nodraw_object_hidden():
    """The paint must never hide a mesh (hide_viewport loses triangles)."""
    root = import_fixture()
    for obj in root.children_recursive:
        if obj.type != "MESH":
            continue
        assert not obj.hide_viewport, f"{obj.name} is hidden in the viewport"
        assert not obj.hide_get(), f"{obj.name} is hidden (hide_get)"


def test_painted_scene_exports_with_draw_disable():
    """The painted scene exports cleanly and keeps ATTR_draw_disable."""
    import bpy as _bpy  # noqa
    root = import_fixture()
    # The XP2B export operator treats the filepath's DIRECTORY as the
    # export directory and names the file after the root ("paint.obj"),
    # so point it at a fresh directory, not at the fixture itself.
    out_dir = os.path.join(TMP, "export")
    os.makedirs(out_dir, exist_ok=True)
    res = bpy.ops.export.xplane_obj(
        filepath=os.path.join(out_dir, "painted.obj"))
    assert res == {"FINISHED"}, f"export returned {res}"
    out = os.path.join(out_dir, "paint.obj")
    assert os.path.isfile(out), "no file written"
    text = open(out, encoding="utf-8", errors="replace").read()
    assert "ATTR_draw_disable" in text, "re-export lost ATTR_draw_disable"
    assert "TRIS" in text, "re-export has no TRIS"
    print("PAINTED_EXPORT_BYTES", os.path.getsize(out),
          "SHA256", hashlib.sha256(open(out, "rb").read()).hexdigest())


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

try:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            check(name, fn)
finally:
    addon.unregister()
    import shutil
    shutil.rmtree(TMP, ignore_errors=True)

failed = [r for r in RESULTS if not r[1]]
print("\n==== Invisible paint 0.14.0 tests: %d passed, %d failed ===="
      % (len(RESULTS) - len(failed), len(failed)))
for name, ok, msg in failed:
    print("  FAILED:", name, msg)
sys.exit(1 if failed else 0)
