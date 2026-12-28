"""Run in Blender 4.1 with -- <XPlane2Blender source directory> <OBJ>.

0.14.2 (MAGNET verbatim) regression test: import an OBJ whose MAGNET
line sits under a rotated keyed_rot carrier on a NON-cockpit layer —
so the importer takes the "verbatim carry" path (the line as a MAGNET
custom attribute on the file root) — and assert the re-export writes
the line back with the file-stack world orientation, not the raw
file-local angles.  The 0.14.1 bug wrote the raw (phi, theta, psi):
on magnet_verbatim.obj (static 90-degree rotation folded into the
carrier) the re-exported magnet came out 90 degrees off
(ORIENTATION_DEV_DEG 89.999999, MAX_MATRIX_ELEM_DIFF 1.352868),
while the position already roundtripped exactly.

The verbatim path is taken only when the layer is not cockpit, and
no public import flow can decide that for a file carrying a MAGNET
(the parser marks such a file cockpit, and the detection agrees), so
this test drives the internal rig builder directly with
cockpit=False — exactly the layer decision a non-cockpit .acf slot
(or a future layer override) would make — and otherwise runs the
real import builders + the real XP2B export.  The native (cockpit)
magnet path is untouched by the fix and is covered by
test_roundtrip.py on magnet.obj and on the real cockpit files.

Default target: test/synthetic/magnet_verbatim.obj (1 MAGNET line,
direction 10/20/30, under a keyed_rot carrier with a static 90-degree
rotation and a 1/2/3 static translation).

Gates (all must pass, else the script raises and prints no PASS):
  1. the root carries the MAGNET custom attribute, and its angles
     are NOT the raw file angles (the correction was applied);
  2. the export writes bytes > 0 with zero XP2B errors;
  3. the re-export carries exactly 1 MAGNET line, at the effective
     rest-pose world position (1, 2, 3), whose world rotation matrix
     (node-stack rotation composed with the line's angles, as
     test_roundtrip.py compares magnets) matches the original within
     1e-3 element-wise — angular deviation at most 0.01 degrees
     (measured 0.000054 deg with the fix; 90 deg without it).
"""
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import bpy
from mathutils import Euler

folder, *rest = sys.argv[sys.argv.index("--") + 1:]
source = rest[0] if rest else str(
    Path(__file__).resolve().parents[1]
    / "test" / "synthetic" / "magnet_verbatim.obj")
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), folder]
import io_xplane2blender as xp
xp.register()
from io_xplane2blender.xplane_types import xplane_file
from xplane_obj_importer import blender_import as bi
from xplane_obj_importer.parser import parse_xplane_obj
import xplane_obj_importer as _addon
_addon.register()

parsed = parse_xplane_obj(source, collect_animations=True, native_rest=True)
assert len(parsed.magnets) == 1, len(parsed.magnets)
magnet = parsed.magnets[0]
print("ORIG_MAGNET:", magnet.debug_name, magnet.magnet_type,
      magnet.position, magnet.direction, "node", magnet.node)

name = os.path.splitext(os.path.basename(source))[0]
parent_collection = bi._new_collection(name, bpy.context.scene.collection)
obj_collection = bi._new_collection(
    os.path.basename(source), parent_collection)
build_context = SimpleNamespace(scene=bpy.context.scene,
                                collection=obj_collection)
resolver = bi.TextureResolver(os.path.dirname(source))
image_cache, missing, failures, materials = {}, set(), [], []
for spec in parsed.material_specs:
    materials.append(bi._make_material(spec, name, resolver, image_cache,
                                       True, missing, failures))
rig = bi._build_animated_objects(
    build_context, parsed, name, source, materials,
    include_hidden=False, export_compatibility=True, cockpit=False)
root = rig["active_object"]
assert rig["export_compatibility_applied"], rig
assert rig["magnet_objects"] == [], rig["magnet_objects"]
assert root.xplane.layer.export_type == "aircraft", (
    root.xplane.layer.export_type)

# Gate 1: the verbatim carry on the root, with corrected angles.
carried = [a for a in root.xplane.customAttributes if a.name == "MAGNET"]
assert len(carried) == 1, [a.name for a in root.xplane.customAttributes]
value = carried[0].value
print("CARRIED_MAGNET:", value)
parts = value.split()
assert len(parts) == 8, parts  # name type x y z phi theta psi
raw_angles = tuple(magnet.direction)
carried_angles = tuple(float(parts[i]) for i in (5, 6, 7))
assert carried_angles != raw_angles, (carried_angles, raw_angles)
# The carried position is the effective rest-pose world position;
# it is checked against the original in gate 3, after the re-parse.
print(f"ANGLES_CORRECTED: raw={raw_angles} carried={carried_angles}")


def _world_rotation(model, node_index, euler_xyz):
    """Same composition as tests/test_roundtrip.py::_world_rotation."""
    r_stack = bi._node_stack_rotation_blender(model, node_index)
    return r_stack @ Euler(euler_xyz, "XYZ").to_matrix()


def _magnet_world_rot(model, mag):
    phi, theta, psi = mag.direction
    return _world_rotation(
        model, mag.node,
        (math.radians(theta), math.radians(psi), math.radians(-phi)))


def _rot_dev_deg(r1, r2):
    # Robust for tiny angles: ||R1-R2||_F = 2*sqrt(2)*sin(delta/2).
    frob = sum((a - b) ** 2 for row1, row2 in zip(r1, r2)
               for a, b in zip(row1, row2)) ** 0.5
    return math.degrees(2.0 * math.asin(
        max(0.0, min(1.0, frob / (2.0 * math.sqrt(2.0))))))


orig_rot = _magnet_world_rot(parsed, magnet)


def _magnet_lines(path):
    out = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            s = line.strip()
            if s.startswith("MAGNET"):
                out.append(tuple(s.split()))
    return out


with TemporaryDirectory() as tmp:
    out_path = os.path.join(tmp, "out.obj")
    obj = xplane_file.createFileFromBlenderRootObject(
        root, bpy.context.view_layer)
    output = obj.write()
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(output)
    n_bytes = os.path.getsize(out_path)

    # Gate 2: a real export, error-free.
    assert n_bytes > 0, n_bytes
    assert not xplane_file.logger.findErrors(), (
        xplane_file.logger.findErrors())

    # Gate 3: the re-exported line, compared as a world orientation.
    lines = _magnet_lines(out_path)
    assert len(lines) == 1, lines
    print("REEXPORT_MAGNET:", lines[0])
    restored = parse_xplane_obj(out_path, collect_animations=True)
    assert len(restored.magnets) == 1, len(restored.magnets)
    rest = restored.magnets[0]
    assert rest.debug_name == magnet.debug_name, rest
    assert rest.magnet_type == magnet.magnet_type, rest
    assert tuple(round(c, 3) for c in rest.world_position_blender) == tuple(
        round(c, 3) for c in magnet.world_position_blender), (
        rest.world_position_blender, magnet.world_position_blender)
    rest_rot = _magnet_world_rot(restored, rest)
    max_elem = max(abs(a - b) for r1, r2 in zip(orig_rot, rest_rot)
                   for a, b in zip(r1, r2))
    dev_deg = _rot_dev_deg(orig_rot, rest_rot)
    print(f"ORIENTATION_DEV_DEG: {dev_deg:.6f}  "
          f"MAX_MATRIX_ELEM_DIFF: {max_elem:.6f}  BYTES: {n_bytes}")
    assert max_elem <= 1e-3, max_elem
    assert dev_deg <= 0.01, dev_deg

print("PASS")
