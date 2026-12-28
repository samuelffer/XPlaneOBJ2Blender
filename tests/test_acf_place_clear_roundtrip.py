"""Place/clear roundtrip check (0.13.0): import a synthetic aircraft via
its .acf with placement ON (the 0.8.1 default), re-export one OBJ with
XPlane2Blender, clear the placement with the internal
``_clear_acf_placement()`` function (the standalone UI operator was
removed in 0.9.0), re-export, and compare both exports with the
single-file export of the same OBJ.  Covers a static OBJ and an
animated (rig) OBJ.

Run in Blender 4.1 with -- <XPlane2Blender source directory>

What this proves (0.13.0, correcting the 0.9.0 expectation that
REGRESSION-0.13 F2 showed to conflict with Fix B):
- the placed export, the cleared export and the single-file export are
  all byte-identical.  Fix B (0.12.1+) emits a static ANIM block for a
  moved root, so the 0.9.0 claim "placement never changes the export"
  stopped holding as soon as the patch existed — the placed export
  carried the slot offset as a static ANIM_trans.  The 0.13.0 fix
  (REGRESSION-0.13 F2) subtracts the tagged placement offset
  (``xplane_acf_prt_ref``) from the root transform before deciding
  whether a static block is due, so a root sitting exactly at its
  placement emits nothing: placement is display-only again, and
  baking it can no longer double-apply the offset when the OBJ is
  re-attached at the same slot (the double-offset trap);
- a placed root moved FURTHER by the user still exports its residual
  only: the static ANIM_trans equals the extra move, never the
  placement + move.  This pins the subtract approach against the
  skip-the-block fallback (which would emit nothing) and against the
  pre-0.13.0 behaviour (which emitted placement + move);
- the per-file root Empty stays at the OBJ datum (DESIGN-0.9 §2.2,
  which moved it to the mesh centroid, was reverted before delivery):
  the placed root sits at placement ⊕ datum, and clearing it restores
  the single-file root location (the datum, for rig and static alike)
  exactly.
"""
import os
import sys
import tempfile
from pathlib import Path

import bpy

folder = sys.argv[sys.argv.index("--") + 1]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), folder]
import io_xplane2blender as xp
xp.register()
from io_xplane2blender.xplane_types import xplane_file
import xplane_obj_importer as addon
addon.register()
from xplane_obj_importer.blender_import import import_file, _clear_acf_placement

HEADER = "I\n800\nOBJ\n"

# Extra user move applied to a placed root (Blender metres) in the
# residual check: deliberately unlike the placement (0, -4.45008,
# -1.34112), so a static block carrying placement + move cannot be
# mistaken for the residual.  In X-Plane coords (Bx, Bz, -By) this is
# (0.5, 0.125, 0.25); placement + move would be (0.5, -1.21612, 4.70008).
RESIDUAL_MOVE = (0.5, -0.25, 0.125)
RESIDUAL_XP = (0.5, 0.125, 0.25)
FULL_XP = (0.5, -1.21612, 4.70008)


def quad_source(animated=False):
    text = HEADER
    for x, y, z, u, v in [(0, 0, 0, 0, 0), (0, 0, 1, 1, 0),
                          (0, 1, 0, 0, 1), (0, 1, 1, 1, 1)]:
        text += f"VT {x} {y} {z} 1 0 0 {u} {v}\n"
    if animated:
        text += ("ANIM_begin\n"
                 "ANIM_rotate_begin 0 0 1 sim/test/rot\n"
                 "ANIM_rotate_key 0.0 0.0\n"
                 "ANIM_rotate_key 1.0 90.0\n")
    text += "IDX10 0 1 2 1 3 2\nTRIS 0 6\n"
    if animated:
        text += "ANIM_rotate_end\nANIM_end\n"
    return text


def export_root(root):
    bpy.context.view_layer.update()
    output = xplane_file.createFileFromBlenderRootObject(
        root, bpy.context.view_layer).write()
    assert not xplane_file.logger.findErrors()
    return output


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


def static_translations(output):
    """First triples of every ANIM_trans line in the export."""
    found = []
    for line in output.splitlines():
        parts = line.split()
        if parts and parts[0] == "ANIM_trans" and len(parts) >= 7:
            found.append(tuple(float(v) for v in parts[1:4]))
    return found


def close(a, b, tol=1e-4):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


tmp = tempfile.mkdtemp(prefix="xp_place_clear_")
for case, animated in (("static", False), ("rig", True)):
    base = os.path.join(tmp, f"synth_pc_{case}")
    os.makedirs(os.path.join(base, "objects"), exist_ok=True)
    source = os.path.join(base, "objects", "b.obj")
    with open(source, "w") as handle:
        handle.write(quad_source(animated))
    acf = (
        "A\n1100\nACF\n\n"
        "P _obja/count 1\n"
        "P _obja/0/_v10_att_file_stl objects/b.obj\n"
        "P _obja/0/_obj_flags 64\n"
        "P _obja/0/_v10_att_x_acf_prt_ref 0.0\n"
        "P _obja/0/_v10_att_y_acf_prt_ref -4.4\n"
        "P _obja/0/_v10_att_z_acf_prt_ref 14.6\n"
    )
    acf_path = os.path.join(base, f"synth_pc_{case}.acf")
    with open(acf_path, "w") as handle:
        handle.write(acf)

    # Single-file import first: its root location is the reference —
    # the OBJ datum for a rig root and for a static (mesh) root alike
    # (DESIGN-0.9 §2.2 reverted: the root stays at the datum).
    clear_scene()
    single = import_file(bpy.context, source, export_compatibility=True,
                         automatic_identification=True)
    single_root_loc = tuple(single.object.location)
    single_output = export_root(single.object)

    # 0.8.1 default: placement ON (no place_by_acf_offsets kwarg passed).
    # 0.14.2: the operator never had an export_compatibility property
    # (only import_file() has it, default True — which is what the
    # operator's execute() passes through, so nothing is lost here);
    # passing it to bpy.ops raised TypeError: keyword unrecognized.
    clear_scene()
    result = bpy.ops.import_scene.xplane_acf(
        filepath=acf_path, automatic_identification=True)
    assert result == {"FINISHED"}, result
    root = next(o for o in bpy.data.objects if o.name == "b")
    assert list(root["xplane_acf_prt_ref"]) == [0.0, -4.4, 14.6, 0.0, 0.0, 0.0]
    # Placement is applied on the root at the datum, so the placed
    # root sits at placement ⊕ single-file root.  The PRT ref
    # (0, -4.4, 14.6) ft in X-Plane axes is (0, -14.6, -4.4) ft in
    # Blender axes, i.e. (0, -4.45008, -1.34112) m.
    offset = (0.0, -14.6 * 0.3048, -4.4 * 0.3048)
    for got, want in zip(root.location, [a + b for a, b in zip(single_root_loc, offset)]):
        assert abs(got - want) < 1e-6, (case, root.location, single_root_loc, offset)
    placed_output = export_root(root)

    # Clear placement with the internal function (0.9.0: the UI operator
    # is gone), then export again.  The root returns to the single-file
    # location — the OBJ datum, for rig and static alike.
    assert _clear_acf_placement(root) is True
    for got, want in zip(root.location, single_root_loc):
        assert abs(got - want) < 1e-6, (case, root.location, single_root_loc)
    assert "xplane_acf_prt_ref" not in root
    assert "xplane_acf_source" not in root
    assert _clear_acf_placement(root) is False
    cleared_output = export_root(root)

    # 0.13.0 (REGRESSION-0.13 F2): the patch subtracts the tagged
    # placement offset before deciding on a static block, so placement
    # does NOT change the export — all three agree, byte-identical.
    # (Pre-0.13.0 this failed: the placed export carried the slot
    # offset as a static ANIM_trans.)
    assert placed_output == cleared_output, f"{case}: placement changed the export"
    assert cleared_output == single_output, f"{case}: cleared export differs from single-file export"
    print(f"PLACE_CLEAR_EXPORT_IDENTICAL [{case}]")

    # 0.13.0 residual check: a placed root moved further by the user
    # exports its residual move only — never placement + move (the
    # pre-0.13.0 behaviour) and never nothing (the skip fallback).
    clear_scene()
    result = bpy.ops.import_scene.xplane_acf(
        filepath=acf_path, automatic_identification=True)
    assert result == {"FINISHED"}, result
    root = next(o for o in bpy.data.objects if o.name == "b")
    assert list(root["xplane_acf_prt_ref"]) == [0.0, -4.4, 14.6, 0.0, 0.0, 0.0]
    root.location = tuple(a + b for a, b in zip(root.location, RESIDUAL_MOVE))
    moved_output = export_root(root)
    trans = static_translations(moved_output)
    # Exactly one static ANIM_trans equals the residual move, and none
    # equals placement + move (the pre-0.13.0 behaviour).  The rig case
    # may carry the animated bone's own pivot static as well, so the
    # count is pinned by matching, not by total.
    residual_hits = [t for t in trans if close(t, RESIDUAL_XP)]
    full_hits = [t for t in trans if close(t, FULL_XP, tol=1e-3)]
    assert len(residual_hits) == 1, (case, trans, RESIDUAL_XP)
    assert not full_hits, (case, trans, FULL_XP)
    print(f"PLACE_CLEAR_RESIDUAL [{case}] static ANIM_trans == residual {residual_hits[0]}")

print("PASS")
