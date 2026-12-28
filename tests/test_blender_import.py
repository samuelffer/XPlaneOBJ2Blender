"""Blender-side integration tests for the X-Plane OBJ8 importer.

Run with:
  blender --background --factory-startup --python tests/test_blender_import.py

The script builds small OBJ8 files and tiny textures in a temporary directory,
imports them through the real operator (bpy.ops.import_scene.xplane_obj) and
checks mesh data, materials, texture resolution and options.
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

import xplane_obj_importer as addon
from xplane_obj_importer.parser import XPlaneObjError

addon.register()

TMP = tempfile.mkdtemp(prefix="xp_obj_test_")
from unittest import SkipTest

RESULTS = []
SKIPPED = []


def bsdf_input(node, key):
    legacy = {"Emission Color": "Emission", "Specular IOR Level": "Specular"}
    return node.inputs[key] if key in node.inputs else node.inputs[legacy[key]]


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


def make_image(rel, size=8, rgba=(0.25, 0.5, 0.75, 1.0), fmt="PNG"):
    """Create a tiny solid image with bpy and save it to disk."""
    path = os.path.join(TMP, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = bpy.data.images.new(os.path.basename(rel), size, size, alpha=True)
    pixels = []
    for _ in range(size * size):
        pixels.extend(rgba)
    img.pixels[:] = pixels
    img.filepath_raw = path
    img.file_format = fmt
    img.save()
    bpy.data.images.remove(img)
    return path


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    # 0.8.0: collections too — the .acf tests must not see stale collections
    # from earlier tests (names would collide and uniquify).
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.actions):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


HEADER = "I\n800\nOBJ\n"


def quad_source(with_seam=False):
    """Two triangles sharing the diagonal, each with opposite-front winding."""
    text = HEADER
    # X-Plane square in the X=0 plane, z in [0,1], y in [0,1].
    # Both triangles face +X in X-Plane (clockwise vertex order seen from +X)
    # and share the diagonal (0,0,0)-(0,1,1) with different UVs on each side.
    vals = [
        (0, 0, 0, 0, 0),      # v0 A
        (0, 0, 1, 1, 0),      # v1 C
        (0, 1, 0, 0, 1),      # v2 B
        (0, 1, 1, 1, 1),      # v3 D
    ]
    for x, y, z, u, v in vals:
        text += f"VT {x} {y} {z} 1 0 0 {u} {v}\n"
    text += "IDX10 0 1 2 1 3 2\n"
    text += "TRIS 0 6\n"
    return text


def run_operator(path, **kwargs):
    # 0.8.0: the 0.7.0 suite guards manual-mode behaviour, so it runs with
    # automatic identification OFF (the operator default is ON).  Auto-mode
    # coverage lives in the test_auto_* tests below, which pass
    # automatic_identification=True explicitly.
    kwargs.setdefault("automatic_identification", False)
    clear_scene()
    result = bpy.ops.import_scene.xplane_obj(filepath=path, **kwargs)
    assert result == {"FINISHED"}, f"operator returned {result}"
    obj = bpy.context.view_layer.objects.active
    assert obj is not None, "no active object"
    return obj


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_mesh_geometry_seam_welding_and_object_transform():
    path = write("geo/mesh.obj", quad_source())
    obj = run_operator(path)
    me = obj.data
    assert tuple(obj.location) == (0.0, 0.0, 0.0), f"object moved: {tuple(obj.location)}"
    assert tuple(obj.rotation_euler) == (0.0, 0.0, 0.0)
    assert tuple(obj.scale) == (1.0, 1.0, 1.0)
    assert len(me.vertices) == 4, f"expected 4 welded vertices, got {len(me.vertices)}"
    assert len(me.loops) == 6
    assert len(me.polygons) == 2
    coords = sorted(tuple(round(c, 5) for c in v.co) for v in me.vertices)
    expected = sorted([
        (0.0, 0.0, 0.0),    # (0,0,0) XP -> (0,0,0)
        (0.0, -1.0, 0.0),   # (0,0,1) XP -> (0,-1,0)
        (0.0, 0.0, 1.0),    # (0,1,0) XP -> (0,0,1)
        (0.0, -1.0, 1.0),   # (0,1,1) XP -> (0,-1,1)
    ])
    assert coords == expected, f"coords {coords} != {expected}"
    # Winding is reversed so both triangles are CCW in Blender and their
    # right-hand normals point +X like the X-Plane front face.
    normals = []
    for poly in me.polygons:
        normals.append(tuple(round(c, 5) for c in poly.normal))
    assert normals == [(1.0, 0.0, 0.0), (1.0, 0.0, 0.0)], f"winding not reversed: {normals}"
    # UVs: per-loop and not vertically flipped.
    uv = me.uv_layers.active.data
    got = [(round(d.uv[0], 5), round(d.uv[1], 5)) for d in uv]
    assert len(got) == 6
    # Triangle 0 loops: A(0,0), B(0,1), C(1,0); triangle 1: C(1,0), B(0,1), D(1,1)
    assert got == [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)], got
    # Custom split normals were supplied per loop (all +X in Blender space).
    assert me.has_custom_normals, "custom normals were not set"
    for cn in me.corner_normals:
        v = cn.vector
        assert abs(v.x - 1.0) < 1e-4 and abs(v.y) < 1e-4 and abs(v.z) < 1e-4, tuple(v)
    assert all(p.use_smooth for p in me.polygons)


def test_textures_material_graph_and_resolution():
    # Textures on disk use different case and a .tga for a referenced .png.
    make_image("tex/CaseTest_BASE.png", rgba=(0.8, 0.2, 0.1, 1.0))
    make_image("tex/CaseTest_LIT.png", rgba=(1.0, 0.9, 0.0, 1.0))
    make_image("tex/CaseTest_NRM.png", rgba=(0.5, 0.5, 1.0, 1.0))
    make_image("tex/alt_albedo.TGA", rgba=(0.1, 0.7, 0.2, 1.0), fmt="TARGA")
    text = HEADER
    text += "TEXTURE casetest_base.png\nTEXTURE_LIT CaseTest_lit.png\nTEXTURE_NORMAL casetest_nrm.png\n"
    text += "GLOBAL_specular 0.6\nATTR_shiny_rat 0.25\nATTR_no_cull\n"
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\nTRIS 0 3\n"
    text += "ATTR_cull\nTEXTURE alt_albedo.png\nTEXTURE_LIT \nTEXTURE_NORMAL \nTRIS 0 3\n"
    path = write("tex/model.obj", text)
    obj = run_operator(path)
    me = obj.data
    assert [m.name for m in me.materials] == ["model_casetest_base_twosided", "model_alt_albedo"], [m.name for m in me.materials]
    m0 = me.materials[0]
    assert m0.use_backface_culling is False
    assert m0["xplane_base_texture"] == "casetest_base.png"
    nodes = m0.node_tree.nodes
    # Blender derives the image datablock name from the resolved path, which on
    # a case-insensitive file system may keep the OBJ spelling; compare folded.
    imgs = {n.image.name.lower(): n for n in nodes if n.bl_idname == "ShaderNodeTexImage" and n.image}
    assert "casetest_base.png" in imgs, imgs.keys()
    assert "casetest_lit.png" in imgs, imgs.keys()
    assert "casetest_nrm.png" in imgs, imgs.keys()
    # LIT feeds emission, base feeds base color, normal map feeds Normal.
    links = m0.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    assert any(l.from_node == imgs["casetest_base.png"] and l.to_socket == bsdf.inputs["Base Color"] for l in links)
    assert any(l.from_node == imgs["casetest_lit.png"] and l.to_socket == bsdf_input(bsdf, "Emission Color") for l in links)
    nmap = [n for n in nodes if n.bl_idname == "ShaderNodeNormalMap"][0]
    assert any(l.from_node == imgs["casetest_nrm.png"] and l.to_node == nmap for l in links)
    assert any(l.from_node == nmap and l.to_socket == bsdf.inputs["Normal"] for l in links)
    # 0.13.0: the _NML alpha channel is the specular map (OBJ8 spec) —
    # it is wired, times the GLOBAL_specular master level, into
    # Specular IOR Level.  This NRM has alpha 1.0, so the effective
    # level stays 0.6; the wiring is what matters.
    spec_links = [l for l in links
                  if l.to_socket == bsdf_input(bsdf, "Specular IOR Level")]
    assert len(spec_links) == 1, spec_links
    mult = spec_links[0].from_node
    assert mult.bl_idname == "ShaderNodeMath", mult.bl_idname
    assert mult.operation == "MULTIPLY", mult.operation
    assert abs(mult.inputs[1].default_value - 0.6) < 1e-5
    assert any(l.from_node == imgs["casetest_nrm.png"]
               and l.to_socket == mult.inputs[0] for l in links), links
    assert abs(bsdf.inputs["Metallic"].default_value - 0.0) < 1e-9
    assert imgs["casetest_nrm.png"].image.colorspace_settings.name == "Non-Color"
    assert imgs["casetest_base.png"].image.colorspace_settings.name == "sRGB"
    assert abs(bsdf.inputs["Roughness"].default_value - 0.75) < 1e-4
    # Second material: .png reference resolved to the .tga on disk, culling back on.
    m1 = me.materials[1]
    assert m1.use_backface_culling is True
    imgs1 = [n.image.name for n in m1.node_tree.nodes if n.bl_idname == "ShaderNodeTexImage" and n.image]
    assert [n.lower() for n in imgs1] == ["alt_albedo.tga"], imgs1
    assert m1["xplane_lit_texture"] == ""
    # GLOBAL_specular applies to the whole object, so the second material has it too.
    assert abs(bsdf_input(m1.node_tree.nodes["Principled BSDF"], "Specular IOR Level").default_value - 0.6) < 1e-5
    # Mesh dimensions in metres.
    dims = tuple(round(v, 5) for v in obj.dimensions)
    assert dims == (0.0, 1.0, 1.0), dims


def test_normal_map_alpha_drives_specular():
    # 0.13.0: the _NML alpha channel is the specular map (OBJ8 spec) —
    # effective specular = GLOBAL_specular master level x per-texel
    # alpha.  A half-alpha NRM with GLOBAL_specular 0.8 wires the
    # multiply factor 0.8 (the effective level is 0.4 per texel).
    make_image("tex2/Half_NRM.png", rgba=(0.5, 0.5, 1.0, 0.5))
    text = HEADER
    text += "TEXTURE half.png\nTEXTURE_NORMAL half_nrm.png\n"
    text += "GLOBAL_specular 0.8\n"
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\nTRIS 0 3\n"
    path = write("tex2/model.obj", text)
    obj = run_operator(path)
    me = obj.data
    assert len(me.materials) == 1, [m.name for m in me.materials]
    m0 = me.materials[0]
    bsdf = m0.node_tree.nodes.get("Principled BSDF")
    links = m0.node_tree.links
    spec_links = [l for l in links
                  if l.to_socket == bsdf_input(bsdf, "Specular IOR Level")]
    assert len(spec_links) == 1, spec_links
    mult = spec_links[0].from_node
    assert mult.bl_idname == "ShaderNodeMath", mult.bl_idname
    assert mult.operation == "MULTIPLY", mult.operation
    assert abs(mult.inputs[1].default_value - 0.8) < 1e-5
    nrm = [n for n in m0.node_tree.nodes
           if n.bl_idname == "ShaderNodeTexImage" and n.image
           and "nrm" in n.image.name.lower()]
    assert len(nrm) == 1, [n.image.name for n in m0.node_tree.nodes
                           if n.bl_idname == "ShaderNodeTexImage"]
    assert any(l.from_node == nrm[0] and l.to_socket == mult.inputs[0]
               for l in links)
    # Metallic stays 0.0: X-Plane has no metallicity channel in a plain
    # TEXTURE_NORMAL (NORMAL_METALNESS, blue channel -> base reflectance,
    # is a separate flag that roundtrips on the layer, not the preview).
    assert abs(bsdf.inputs["Metallic"].default_value - 0.0) < 1e-9


def test_missing_texture_and_untextured_materials():
    text = HEADER + "TEXTURE does_not_exist.png\n"
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\nTRIS 0 3\n"
    text += "ATTR_diffuse_rgb 0.5 0.5 0.5\nTEXTURE \nTRIS 0 3\n"
    path = write("missing/model.obj", text)
    obj = run_operator(path)
    mats = list(obj.data.materials)
    assert len(mats) == 2
    m0, m1 = mats
    assert m0["xplane_base_texture"] == "does_not_exist.png"
    assert not [n for n in m0.node_tree.nodes if n.bl_idname == "ShaderNodeTexImage" and n.image]
    # Missing texture gets a visible fallback colour instead of white.
    col = m0.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value
    assert col[0] > 0.5 and col[1] < 0.3, tuple(col)
    col1 = m1.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value
    assert abs(col1[0] - 0.4) < 1e-4, tuple(col1)


def test_blend_modes_and_cockpit_material():
    text = HEADER + "TEXTURE a.png\n"
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\nTRIS 0 3\n"
    text += "ATTR_no_blend 0.3\nTRIS 0 3\n"
    text += "ATTR_blend\nBLEND_GLASS\nTRIS 0 3\n"
    text += "ATTR_cockpit\nTRIS 0 3\n"
    text += "ATTR_cockpit_lit_only\nTRIS 0 3\n"
    path = write("blend/model.obj", text)
    obj = run_operator(path)
    mats = list(obj.data.materials)
    assert len(mats) == 5, [m.name for m in mats]
    assert mats[0]["xplane_blend_mode"] == "blend" and mats[0]["xplane_cockpit_mode"] == ""
    assert mats[1]["xplane_blend_mode"] == "no_blend"
    assert hasattr(mats[1], "alpha_threshold") and abs(mats[1].alpha_threshold - 0.3) < 1e-4
    assert mats[2]["xplane_blend_mode"] == "glass"
    assert mats[3]["xplane_dynamic_panel"] is True
    assert mats[4]["xplane_cockpit_mode"] == "lit_only" and mats[4]["xplane_dynamic_panel"] is False
    # Dynamic panel material uses a neutral base colour, not a texture.
    assert not [n for n in mats[3].node_tree.nodes if n.bl_idname == "ShaderNodeTexImage" and n.image]
    # Per-face material indices.
    assert sorted({p.material_index for p in obj.data.polygons}) == [0, 1, 2, 3, 4]
    # Default X-Plane alpha blend must not use 4.1's un-sorted BLEND pass
    # (which showed far faces through near faces); only glass stays blended.
    if bpy.app.version >= (4, 2, 0):
        assert mats[0].surface_render_method == "DITHERED"
        assert mats[1].surface_render_method == "DITHERED"
        assert mats[2].surface_render_method == "BLENDED"
    else:
        assert mats[0].blend_method == "HASHED", mats[0].blend_method
        assert mats[1].blend_method == "CLIP", mats[1].blend_method
        assert mats[2].blend_method == "BLEND", mats[2].blend_method
        assert mats[0].shadow_method == "HASHED"
        assert mats[2].shadow_method == "HASHED"


def test_lod_hidden_and_animation_options():
    text = HEADER
    # v0..2 base, v3..5 LOD1, v6..8 LOD2, v9..11 hidden
    for base, off in ((0, 0), (1, 0), (2, 0), (9, 0)):
        text += f"VT {base + off} 0 0 1 0 0 0 0\nVT {base + off} 0 1 1 0 0 1 0\nVT {base + off} 1 0 1 0 0 0 1\n"
    text += "IDX10 0 1 2 3 4 5 6 7 8 9 10 11\n"
    text += "TRIS 0 3\nATTR_LOD 0 100\nTRIS 3 3\n"
    text += "ATTR_draw_disable\nTRIS 9 3\nATTR_draw_enable\n"
    text += "ANIM_begin\nANIM_trans 0 0 5 0 0 5 0 1 sim/test\nTRIS 9 3\nANIM_end\n"
    text += "ATTR_LOD 100 500\nTRIS 6 3\n"
    path = write("opts/model.obj", text)

    obj = run_operator(path)
    # 0.12.0 (B1): secondary LODs are kept now (the 0.11.0 parser
    # dropped every LOD above 0) — base + first LOD + animated
    # hidden-off triangle + LOD2 triangle (moved z+5 in X-Plane =>
    # y-5 in Blender).
    assert len(obj.data.polygons) == 4, len(obj.data.polygons)
    assert obj["xplane_triangle_count"] == 4
    ys = [v.co.y for v in obj.data.vertices]
    assert min(ys) <= -4.99, "animation rest pose was not applied by default"

    obj = run_operator(path, include_hidden=True)
    assert len(obj.data.polygons) == 5, len(obj.data.polygons)
    assert obj["xplane_hidden_included"] is True

    obj = run_operator(path, include_hidden=True, apply_animation_pose=False)
    assert len(obj.data.polygons) == 5
    assert min(v.co.y for v in obj.data.vertices) >= -1.01, "animation pose should be disabled"
    assert obj["xplane_pose"] == "none"


def test_parked_ground_pose_keyed_gear_and_placement():
    text = HEADER + "VT 0 10 0 1 0 0 0 0\nVT 0 10 1 1 0 0 0 1\nVT 1 10 0 1 0 0 0 0\nIDX10 0 1 2\n"
    # Gear door: constant-looking keys vary (0 closed, 1 open 90 deg about XP X).
    text += ("ANIM_begin\nANIM_rotate_begin 1 0 0 KA350/3d_anim/gear_1_door\n"
             "ANIM_rotate_key 1 90\nANIM_rotate_key 0 0\nANIM_rotate_end\nTRIS 0 3\nANIM_end\n")
    # Fuel-cap-like translation: keys carry the whole placement (~6 m away).
    text += ("ANIM_begin\nANIM_trans_begin KA350/eanim/fuel_cap\n"
             "ANIM_trans_key 0 6 0 0\nANIM_trans_key 1 6 0 1\nANIM_trans_end\nTRIS 0 3\nANIM_end\n")
    # Third-party cabin dataref with a small varying delta: evaluated at its
    # dataref-0 key (0,0,0 here), so the seat stays at the modelled position.
    text += ("ANIM_begin\nANIM_trans_begin KA350/ianim/seat\n"
             "ANIM_trans_key 0 0 0 0\nANIM_trans_key 1 0 0 0.1\nANIM_trans_end\nTRIS 0 3\nANIM_end\n")
    path = write("pose/model.obj", text)

    obj = run_operator(path)
    # Default = parked pose: door opened, cap placed at dataref 0, seat at its 0 key.
    assert obj["xplane_pose"] == "rest"
    assert obj["xplane_keyframe_blocks"] == 3
    assert obj["xplane_evaluated_keyframe_blocks"] == 3
    assert obj["xplane_ground_keyframe_blocks"] == 1
    zs = sorted(round(v.co.z, 3) for v in obj.data.vertices)
    xs = sorted(round(v.co.x, 3) for v in obj.data.vertices)
    ys = sorted(round(v.co.y, 3) for v in obj.data.vertices)
    # Door rotated +90 deg about XP X -> XP y 10..0 => Blender y down to -10.
    assert min(ys) <= -9.9, ys
    # Cap placed at its dataref-0 keys (XP x+6): if ignored, max x would be 1.
    assert max(xs) >= 5.99 and max(xs) <= 7.01, xs
    # Seat dataref-0 key is the identity: knee z stays at 10 (XP y=10).
    assert max(zs) == 10.0, zs
    # Explicit evaluate_keyframes overrides parked defaults (all at dataref 0).
    obj = run_operator(path, evaluate_keyframes=True, animation_value=0.0)
    assert obj["xplane_pose"] == "dataref=0"
    assert obj["xplane_ground_keyframe_blocks"] == 0
    assert obj["xplane_evaluated_keyframe_blocks"] == 3


def test_rejects_non_obj8_without_creating_objects():
    path = write("bad/wavefront.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    clear_scene()
    try:
        bpy.ops.import_scene.xplane_obj(filepath=path)
    except RuntimeError as exc:
        assert "not an X-Plane OBJ8" in str(exc), str(exc)
    else:
        raise AssertionError("operator did not fail on a Wavefront OBJ")
    assert len(bpy.context.scene.objects) == 0, "failed import created objects"


def test_preexisting_selection_is_deselected_and_import_keeps_other_objects():
    path = write("geo/mesh2.obj", quad_source())
    clear_scene()
    cube_mesh = bpy.data.meshes.new("KeepMe")
    cube = bpy.data.objects.new("KeepMe", cube_mesh)
    bpy.context.scene.collection.objects.link(cube)
    cube.select_set(True)
    bpy.context.view_layer.objects.active = cube
    res = bpy.ops.import_scene.xplane_obj(filepath=path)
    assert res == {"FINISHED"}
    obj = bpy.context.view_layer.objects.active
    assert obj.name == "mesh2"
    assert obj.select_get() is True and cube.select_get() is False
    assert cube.name in bpy.context.scene.objects
    # Imported object did not inherit the cube's transform.
    assert tuple(obj.location) == (0.0, 0.0, 0.0)


def test_import_twice_gives_independent_meshes_materials_and_images():
    path = write("tex/model2.obj", HEADER + "TEXTURE casetest_base.png\n"
                 "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\nTRIS 0 3\n")
    clear_scene()
    bpy.ops.import_scene.xplane_obj(filepath=path)
    bpy.ops.import_scene.xplane_obj(filepath=path)
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert len(objs) == 2
    assert objs[0].data is not objs[1].data
    names = [o.name for o in objs]
    assert len(set(names)) == 2, names
    # Image datablocks are shared through check_existing, not duplicated.
    loaded = [i.name.lower() for i in bpy.data.images if i.name.lower().startswith("casetest_base")]
    assert len(loaded) == 1, (loaded, [i.name for i in bpy.data.images])


def test_header_a_and_crlf_and_latin1():
    body = "TEXTURE avi\xe3o.png\r\nVT 0 0 0 1 0 0 0 0\r\nVT 0 0 1 1 0 0 1 0\r\nVT 0 1 0 1 0 0 0 1\r\nIDX10 0 1 2\r\nTRIS 0 3\r\n"
    path = write("enc/a_model.obj", "A\r\n800\r\nOBJ\r\n" + body, encoding="latin-1")
    obj = run_operator(path, use_textures=False)
    assert len(obj.data.polygons) == 1
    assert obj.data.materials[0]["xplane_base_texture"] == "avi\xe3o.png"
    assert obj["xplane_obj_version"] == 800


# ---------------------------------------------------------------------------
# Beta animation rig tests
# ---------------------------------------------------------------------------

def animated_source():
    """Two triangles: one under a static + keyed rotation, one under a keyed
    translation, both driven by 0..1 datarefs."""
    text = quad_source().replace(
        "TRIS 0 6\n",
        "ANIM_begin\n"
        "ANIM_trans 0 0 5 0 0 5\n"
        "ANIM_rotate_begin 0 0 1 sim/test/rot\n"
        "ANIM_rotate_key 0 0\n"
        "ANIM_rotate_key 1 90\n"
        "ANIM_rotate_end\n"
        "TRIS 0 3\n"
        "ANIM_end\n"
        "ANIM_begin\n"
        "ANIM_trans_begin sim/test/trans\n"
        "ANIM_trans_key 0 0 0 0\n"
        "ANIM_trans_key 1 2 0 0\n"
        "ANIM_trans_end\n"
        "TRIS 3 3\n"
        "ANIM_end\n",
    )
    return text


def world_corner_points():
    """Evaluated polygon-corner positions of every mesh in the scene."""
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        ev = obj.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ev.matrix_world
        for poly in me.polygons:
            for li in poly.loop_indices:
                co = mw @ me.vertices[me.loops[li].vertex_index].co
                pts.append((co.x, co.y, co.z))
        ev.to_mesh_clear()
    return pts


def assert_same_points(actual, expected, tol=2e-3):
    assert len(actual) == len(expected), (len(actual), len(expected))
    a = sorted(actual, key=lambda p: (round(p[0], 2), round(p[1], 2), round(p[2], 2)))
    e = sorted(expected, key=lambda p: (round(p[0], 2), round(p[1], 2), round(p[2], 2)))
    worst = max(
        max(abs(a[i][k] - e[i][k]) for k in range(3)) for i in range(len(a))
    )
    assert worst <= tol, f"point sets differ by {worst}"


def test_animation_rig_hierarchy_actions_and_preview_frames():
    path = write("anim/rig.obj", animated_source())
    # Reference poses through the existing static import path.
    rest_obj = run_operator(path)
    rest_pts = world_corner_points()
    assert len(rest_obj.data.polygons) == 2
    material_names = [m.name for m in rest_obj.data.materials]
    assert len(material_names) >= 1

    pose_obj = run_operator(path, evaluate_keyframes=True, animation_value=1.0)
    max_pts = world_corner_points()
    run_operator(path, evaluate_keyframes=True, animation_value=0.0)
    min_pts = world_corner_points()
    assert max_pts != rest_pts

    # Rig import.  The rig is independent of the static-pose options: they
    # are ignored in rig mode.
    obj = run_operator(
        path, import_animations=True, apply_animation_pose=False,
        evaluate_keyframes=True, animation_value=1.0,
    )
    assert obj["xplane_animation_import"] == "beta"
    assert obj["xplane_animated_nodes"] == 2
    assert obj["xplane_animation_meshes"] == 2
    assert obj["xplane_animation_actions"] == 2
    assert obj["xplane_pose"] == "anim-native"
    # Empties are scaled to the object instead of the old fixed 0.07 m:
    # findable on metre-scale aircraft, not giant on small parts.
    assert 0.15 <= obj["xplane_animation_empty_size"] <= 0.5
    assert 0.3 <= obj["xplane_animation_root_empty_size"] <= 0.8
    datarefs = json.loads(obj["xplane_animation_datarefs"])
    assert datarefs == {"sim/test/rot": [0.0, 1.0], "sim/test/trans": [0.0, 1.0]}, datarefs

    scene = bpy.context.scene
    assert scene.frame_start == 0 and scene.frame_end >= 100 and scene.frame_current == 0, (
        scene.frame_start, scene.frame_end, scene.frame_current
    )
    meshes = [o for o in scene.objects if o.type == "MESH"]
    empties = [o for o in scene.objects if o.type == "EMPTY"]
    # Compact rig: one root Empty (the file has no root-level triangles), the
    # two animated Empties and no static/inverse bookkeeping Empties.
    assert len(meshes) == 2 and len(empties) == 3, (len(meshes), len(empties))
    assert obj.type == "EMPTY" and obj.parent is None
    assert obj["xplane_animation_empties"] == 3
    for mesh_obj in meshes:
        assert [m.name for m in mesh_obj.data.materials] == material_names
    # Static/inverse placement Empties are gone; meshes sit directly under
    # their nearest animated Empty or under the root.
    for mesh_obj in meshes:
        assert mesh_obj.parent is not None and mesh_obj.parent.type == "EMPTY"

    keyed = {e["xplane_node_kind"]: e for e in empties if e.get("xplane_animated")}
    assert set(keyed) == {"keyed_rot", "keyed_trans"}, keyed
    rot_empty = keyed["keyed_rot"]
    trans_empty = keyed["keyed_trans"]
    assert rot_empty["xplane_dataref"] == "sim/test/rot"
    # Keyed nodes whose nearest animated ancestor is the root hang directly
    # under the root Empty (no intermediate static Empty).
    assert rot_empty.parent is obj, rot_empty.parent
    assert trans_empty.parent is obj
    # Static placement folded into the Empty: X-Plane (0, 0, 5) -> (0, -5, 0).
    assert tuple(round(v, 5) for v in rot_empty.matrix_local.translation) == (0.0, -5.0, 0.0)
    # X-Plane +Z maps to Blender -Y, so the X-Plane Z rotation axis is -Y.
    rot_axis = tuple(round(v, 5) for v in rot_empty.rotation_axis_angle[1:])
    assert rot_axis == (0.0, -1.0, 0.0), rot_axis
    assert trans_empty["xplane_keys"].startswith("[[0.0,[0.0,0.0,0.0]],[1.0,[2.0,0.0,0.0]]]")

    rot_action = rot_empty.animation_data.action
    assert len(rot_action.fcurves) == 1
    fc = rot_action.fcurves[0]
    assert fc.data_path == "rotation_axis_angle" and fc.array_index == 0
    frames = [round(k.co[0], 4) for k in fc.keyframe_points]
    values = [k.co[1] for k in fc.keyframe_points]
    assert frames == [0.0, 1.0, 100.0], frames
    assert abs(values[0]) < 1e-6 and abs(values[1]) < 1e-6
    assert abs(values[2] - math.radians(90.0)) < 1e-5, values
    assert all(k.interpolation == "LINEAR" for k in fc.keyframe_points)
    assert rot_empty.rotation_mode == "AXIS_ANGLE"

    trans_action = trans_empty.animation_data.action
    assert len(trans_action.fcurves) == 3
    x_curve = next(c for c in trans_action.fcurves if c.data_path == "location" and c.array_index == 0)
    assert [round(k.co[0], 4) for k in x_curve.keyframe_points] == [0.0, 1.0, 100.0]
    assert [round(k.co[1], 5) for k in x_curve.keyframe_points] == [0.0, 0.0, 2.0]

    # Frame 0 is the native rest pose (dataref 0); frames 1 and 100 are the dataref ends.
    # The rig geometry matches the static geometry exactly: the root
    # Empty stays at the OBJ datum (DESIGN-0.9 §2.2 was reverted — the
    # root is the file anchor), and the rebase preserves world geometry
    # to ~2e-6 m, so the shape and the pose must match exactly.
    scene.frame_set(0)
    assert_same_points(world_corner_points(), rest_pts)
    scene.frame_set(1)
    assert_same_points(world_corner_points(), min_pts)
    scene.frame_set(100)
    assert_same_points(world_corner_points(), max_pts)
    scene.frame_set(50)
    mid_pts = world_corner_points()
    assert mid_pts != min_pts and mid_pts != max_pts
    # Repeated frame evaluation is deterministic and no static operator state
    # changed the imported rig.
    scene.frame_set(100)
    assert_same_points(world_corner_points(), max_pts)


def test_animation_rig_default_import_stays_static_and_rig_is_optional():
    path = write("anim/rig_optional.obj", animated_source())
    obj = run_operator(path)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert len(meshes) == 1
    assert not any(o.type == "EMPTY" for o in bpy.context.scene.objects)
    assert "xplane_animation_import" not in obj
    assert len(bpy.data.actions) == 0, [a.name for a in bpy.data.actions]
    assert obj["xplane_keyframe_blocks"] == 2 and obj["xplane_evaluated_keyframe_blocks"] == 2

    # Importing the same file with the rig option afterwards works, keeps the
    # static object and gives unique names/actions.
    res = bpy.ops.import_scene.xplane_obj(filepath=path, import_animations=True)
    assert res == {"FINISHED"}
    rig_obj = bpy.context.view_layer.objects.active
    assert rig_obj.name != obj.name
    assert rig_obj["xplane_animation_import"] == "beta"
    assert len([o for o in bpy.context.scene.objects if o.type == "MESH"]) == 3
    assert len([a for a in bpy.data.actions if a.name.endswith("_Action")]) == 2
    assert all(o.name != rig_obj.name for o in bpy.context.scene.objects if o is not rig_obj)


def test_animation_rig_gear_native_rest_pose():
    # 0.6.0: rig mode is native -- frame 0 is the OBJ as written (dataref 0,
    # gear up), with no parked / ground-pose correction.  The static import
    # still uses the parked pose, so frame 100 (dataref 1, gear down) is the
    # one that matches the static import, not frame 0.
    text = HEADER
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\n"
    text += (
        "ANIM_begin\n"
        "ANIM_trans_begin sim/flightmodel2/gear/deploy_ratio[0]\n"
        "ANIM_trans_key 0 0 0 0\n"
        "ANIM_trans_key 1 0 -1 0\n"
        "ANIM_trans_end\n"
        "ANIM_rotate_begin 0 0 1 sim/flightmodel2/gear/deploy_ratio[0]\n"
        "ANIM_rotate_key 0 0\n"
        "ANIM_rotate_key 1 90\n"
        "ANIM_rotate_end\n"
        "TRIS 0 3\nANIM_end\n"
    )
    path = write("anim/gear.obj", text)
    run_operator(path)
    rest_pts = world_corner_points()
    obj = run_operator(path, import_animations=True)
    scene = bpy.context.scene
    assert obj["xplane_pose"] == "anim-native"
    assert obj["xplane_ground_keyframe_blocks"] == 0
    keyed = [o for o in scene.objects if o.get("xplane_animated")]
    assert len(keyed) == 2
    assert all(e["xplane_rest_dataref_value"] == 0.0 for e in keyed), [e["xplane_rest_dataref_value"] for e in keyed]
    assert json.loads(obj["xplane_animation_warnings"]) == []
    rot_empty = next(e for e in keyed if e["xplane_node_kind"] == "keyed_rot")
    fc = rot_empty.animation_data.action.fcurves[0]
    # Frame 0 is native (dataref 0, gear up, 0 deg); frame 100 is gear down (90 deg).
    assert abs(fc.keyframe_points[0].co[1]) < 1e-6
    assert abs(fc.keyframe_points[1].co[1]) < 1e-6
    assert abs(fc.keyframe_points[2].co[1] - math.radians(90.0)) < 1e-5
    scene.frame_set(0)
    assert world_corner_points() != rest_pts
    scene.frame_set(100)
    # Root stays at the OBJ datum (DESIGN-0.9 §2.2 reverted), so the
    # rig geometry matches the static geometry exactly.
    assert_same_points(world_corner_points(), rest_pts)


def test_animation_rig_shared_dataref_preview_interpolates_and_extrapolates():
    blocks = (
        "ANIM_begin\n"
        "ANIM_rotate_begin 0 0 1 sim/shared\n"
        "ANIM_rotate_key 0 0\n"
        "ANIM_rotate_key 2 60\n"
        "ANIM_rotate_end\n"
        "TRIS 0 3\n"
        "ANIM_end\n"
        "ANIM_begin\n"
        "ANIM_rotate_begin 0 0 1 sim/shared\n"
        "ANIM_rotate_key 1 10\n"
        "ANIM_rotate_key 2 50\n"
        "ANIM_rotate_end\n"
        "TRIS 3 3\n"
        "ANIM_end\n"
    )
    path = write("anim/shared_dataref.obj", quad_source().replace("TRIS 0 6\n", blocks))
    run_operator(path, import_animations=True)
    scene = bpy.context.scene
    anims = sorted(
        (e for e in scene.objects if e.get("xplane_animated")),
        key=lambda e: int(e["xplane_node_index"]),
    )
    assert len(anims) == 2
    first, second = anims
    f1 = first.animation_data.action.fcurves[0]
    f2 = second.animation_data.action.fcurves[0]
    # Shared domain [0, 2]: frame 1 is dataref 0, frame 100 is dataref 2.
    # Whole preview frames only (the XPlane2Blender exporter samples integer
    # frames): dataref 1 lands on frame 50 and every frame is an integer.
    assert [round(k.co[0], 4) for k in f1.keyframe_points] == [0.0, 1.0, 100.0]
    assert [round(k.co[0], 4) for k in f2.keyframe_points] == [0.0, 1.0, 50.0, 100.0]
    for curve in (f1, f2):
        assert all(float(k.co[0]).is_integer() for k in curve.keyframe_points), list(curve.keyframe_points)
        assert all(k.interpolation == "LINEAR" for k in curve.keyframe_points)
    deg = math.degrees
    assert abs(deg(f1.keyframe_points[1].co[1])) < 1e-4
    assert abs(deg(f1.keyframe_points[2].co[1]) - 60.0) < 1e-4
    # The second node's own keys start at dataref 1, so at dataref 0 it
    # extrapolates linearly (10 - 40 = -30 deg at frame 1 and at rest frame 0).
    assert abs(deg(f2.keyframe_points[0].co[1]) + 30.0) < 1e-4
    assert abs(deg(f2.keyframe_points[1].co[1]) + 30.0) < 1e-4
    assert abs(deg(f2.keyframe_points[2].co[1]) - 10.0) < 1e-4
    assert abs(deg(f2.keyframe_points[3].co[1]) - 50.0) < 1e-4
    # Exact dataref-1 key at frame 50 and linear preview interpolation
    # halfway between the extrapolated frame-1 value and that key.
    scene.frame_set(50)
    assert abs(deg(second.rotation_axis_angle[0]) - 10.0) < 1e-3, deg(second.rotation_axis_angle[0])
    scene.frame_set(25, subframe=0.5)
    assert abs(deg(second.rotation_axis_angle[0]) + 10.0) < 1e-3, deg(second.rotation_axis_angle[0])
    # The first node follows its own two keys across the shared domain.
    scene.frame_set(1)
    assert abs(deg(first.rotation_axis_angle[0])) < 1e-4
    scene.frame_set(100)
    assert abs(deg(first.rotation_axis_angle[0]) - 60.0) < 1e-3


def test_animation_rig_folds_static_placement_pivots_and_nested_keys():
    # XPlane2Blender-style structure: static placement, a constant (static)
    # rotation, a pivot translation around a keyed rotation, the inverse pivot
    # translation, and a keyed translation nested inside the keyed rotation.
    blocks = (
        "ANIM_begin\n"
        "ANIM_trans 1 2 3 1 2 3\n"
        "ANIM_rotate 0 0 1 90 90 0 1\n"
        "ANIM_trans 0.5 0 0 0.5 0 0\n"
        "ANIM_rotate_begin 0 0 1 sim/a\n"
        "ANIM_rotate_key 0 10\n"
        "ANIM_rotate_key 1 50\n"
        "ANIM_rotate_end\n"
        "ANIM_trans -0.5 0 0 -0.5 0 0\n"
        "TRIS 0 3\n"
        "ANIM_begin\n"
        "ANIM_trans_begin sim/b\n"
        "ANIM_trans_key 0 0 0 0\n"
        "ANIM_trans_key 1 1 0 0\n"
        "ANIM_trans_end\n"
        "TRIS 3 3\n"
        "ANIM_end\n"
        "TRIS 0 3\n"
        "ANIM_end\n"
    )
    path = write("anim/nested.obj", quad_source().replace("TRIS 0 6\n", blocks))

    run_operator(path)
    rest_pts = world_corner_points()
    run_operator(path, evaluate_keyframes=True, animation_value=0.0)
    min_pts = world_corner_points()
    run_operator(path, evaluate_keyframes=True, animation_value=1.0)
    max_pts = world_corner_points()
    assert rest_pts == min_pts and rest_pts != max_pts

    obj = run_operator(path, import_animations=True)
    scene = bpy.context.scene
    meshes = [o for o in scene.objects if o.type == "MESH"]
    empties = [o for o in scene.objects if o.type == "EMPTY"]
    keyed = [e for e in empties if e.get("xplane_animated")]
    # Two animated Empties + one root Empty (the file has no root-level
    # triangles); two mesh buckets: geometry under the keyed rotation (both
    # the first and third triangles, merged) and under the nested keyed trans.
    assert len(keyed) == 2 and len(empties) == 3, (len(keyed), len(empties))
    assert len(meshes) == 2, len(meshes)
    assert obj.type == "EMPTY"
    rot_empty = next(e for e in keyed if e["xplane_node_kind"] == "keyed_rot")
    trans_empty = next(e for e in keyed if e["xplane_node_kind"] == "keyed_trans")
    # Keyed-to-keyed hierarchy is preserved: trans hangs under rot, even with
    # the static inverse-pivot translation between them in the OBJ.
    assert rot_empty.parent is obj
    assert trans_empty.parent is rot_empty
    # No static/inverse-pivot Empties are created; their transforms live in
    # the Empty base transform and in the mesh vertices.
    mesh_parents = sorted(m.parent.name if m.parent else "" for m in meshes)
    assert mesh_parents == sorted([rot_empty.name, trans_empty.name]), mesh_parents
    tris_per_bucket = sorted(len(m.data.polygons) for m in meshes)
    assert tris_per_bucket == [1, 2], tris_per_bucket

    # Root stays at the OBJ datum (DESIGN-0.9 §2.2 reverted), so the
    # rig geometry matches the static geometry exactly.
    scene.frame_set(0)
    assert_same_points(world_corner_points(), rest_pts)
    scene.frame_set(1)
    assert_same_points(world_corner_points(), min_pts)
    scene.frame_set(100)
    assert_same_points(world_corner_points(), max_pts)


def test_export_compatibility_reports_unavailable_without_xplane2blender():
    # 0.14.0: export compatibility is automatic — there is no operator
    # option anymore.  Without XPlane2Blender the import still
    # finishes, the root is tagged "unavailable", and the report warns
    # with the real reason (no XP2B) instead of erroring.
    path = write("anim/rig_compat.obj", animated_source())
    if hasattr(bpy.types.Object, "xplane"):
        return  # XPlane2Blender registered: covered by the real export probe.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        obj = run_operator(path, import_animations=True)
    assert obj["xplane_export_compatibility"] == "unavailable"
    assert obj["xplane_animation_import"] == "beta"
    report = buf.getvalue()
    assert "XPlane2Blender is not installed/enabled" in report, report
    assert "import proceeded without export compatibility" in report, report
    static_obj = run_operator(path)
    assert static_obj["xplane_export_compatibility"] == "unavailable"


def test_mixed_mesh_root_owns_selected_animation_controls():
    source = quad_source().replace("TRIS 0 6", (
        "TRIS 0 3\nANIM_begin\nANIM_rotate 0 1 0 0 90 0 1 sim/test/door\n"
        "TRIS 3 3\nANIM_end"
    ))
    root = run_operator(write("anim/mixed.obj", source), import_animations=True)
    assert root.type == "MESH"
    control, = root.children
    assert control.select_get() and control.animation_data.action
    assert control["xplane_dataref"] == "sim/test/door"
    assert control.children[0].type == "MESH"


def test_animation_rig_flat_file_has_no_animated_nodes():
    path = write("anim/static_only.obj", quad_source())
    obj = run_operator(path, import_animations=True)
    assert obj["xplane_animation_import"] == "beta"
    assert obj["xplane_animated_nodes"] == 0
    assert obj["xplane_animation_actions"] == 0
    assert obj["xplane_animation_meshes"] == 1
    assert not any(o.type == "EMPTY" for o in bpy.context.scene.objects)
    assert len(obj.data.polygons) == 2


def test_animation_rig_hide_show_visibility_empties():
    # 0.7.0: ANIM_hide/show become visibility Empties (no Action, no value
    # F-curve, nothing hidden in the viewport).  One rule sits inside a
    # keyed rotation block (visibility Empty under the rot Empty), the other
    # at root level; a third triangle stays outside any visibility block.
    text = HEADER
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\n"
    text += "VT 2 0 0 1 0 0 0 0\nVT 2 0 1 1 0 0 1 0\nVT 2 1 0 1 0 0 0 1\n"
    text += "VT 4 0 0 1 0 0 0 0\nVT 4 0 1 1 0 0 1 0\nVT 4 1 0 1 0 0 0 1\n"
    text += "IDX10 0 1 2 3 4 5 6 7 8\n"
    text += (
        "ANIM_begin\n"
        "ANIM_rotate_begin 0 0 1 sim/test/door\n"
        "ANIM_rotate_key 0 0\n"
        "ANIM_rotate_key 1 90\n"
        "ANIM_rotate_end\n"
        "ANIM_begin\n"
        "ANIM_show 0 1 sim/test/door_open\n"
        "TRIS 0 3\n"
        "ANIM_end\n"
        "ANIM_end\n"
        "ANIM_begin\n"
        "ANIM_hide 0 0 #hide_ever\n"
        "TRIS 3 3\n"
        "ANIM_end\n"
        "TRIS 6 3\n"
    )
    path = write("anim/vis.obj", text)

    # Static import keeps all three triangles and ignores the rules.
    run_operator(path)
    assert len(world_corner_points()) == 9

    obj = run_operator(path, import_animations=True)
    scene = bpy.context.scene
    assert obj["xplane_visibility_nodes"] == 2
    assert obj["xplane_animated_nodes"] == 1
    vis = [o for o in scene.objects if o.get("xplane_node_kind") == "visibility"]
    assert len(vis) == 2, [o.name for o in vis]
    for empty in vis:
        # No Action, no transform curves: a visibility Empty is a carrier only.
        assert empty.animation_data is None or empty.animation_data.action is None
        assert empty.get("xplane_animated") is False
        assert not empty.hide_viewport and not empty.hide_render
    keyed = [o for o in scene.objects if o.get("xplane_animated")]
    assert len(keyed) == 1
    rot_empty = keyed[0]
    inner_vis = next(o for o in vis if o["xplane_parent_key"] == rot_empty["xplane_node_index"])
    assert inner_vis.parent is rot_empty
    rules = json.loads(inner_vis["xplane_keys"])
    assert rules == [["show", 0.0, 1.0, "sim/test/door_open", 0.0]], rules
    outer_vis = next(o for o in vis if o is not inner_vis)
    assert json.loads(outer_vis["xplane_keys"]) == [["hide", 0.0, 0.0, "", 0.0]]
    assert outer_vis.parent is obj
    # Meshes sit under their carrier: one under the inner visibility Empty,
    # one under the outer one, and the root-level triangle is the root mesh
    # itself (obj, no parent).
    meshes = [o for o in scene.objects if o.type == "MESH"]
    assert len(meshes) == 3, len(meshes)
    assert obj in meshes
    assert sorted(m.parent.name for m in meshes if m is not obj) == sorted(
        [inner_vis.name, outer_vis.name])
    for mesh in meshes:
        assert not mesh.hide_viewport and not mesh.hide_render
    # Rig warnings are empty: visibility Empties are exempt from the Action
    # requirement (see _validate_rig_empties).
    assert json.loads(obj["xplane_animation_warnings"]) == []
    # Frame 0 geometry matches the static import exactly: the visibility
    # Empty carries its effective transform, so nothing moves.
    scene.frame_set(0)
    run_operator(path)
    rest_pts = world_corner_points()
    run_operator(path, import_animations=True)
    scene.frame_set(0)
    assert_same_points(world_corner_points(), rest_pts)


def test_animation_rig_keyframe_loop_kept_on_empty():
    # 0.7.0: ANIM_keyframe_loop inside a key table is kept on the keyed
    # Empty (xplane_loop); the XPlane2Blender dataref copy is checked by
    # the roundtrip test, which runs with the exporter registered.
    text = HEADER
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\n"
    text += (
        "ANIM_begin\n"
        "ANIM_rotate_begin 0 0 1 sim/test/wheel\n"
        "ANIM_rotate_key 0 0\n"
        "ANIM_rotate_key 1 360\n"
        "ANIM_keyframe_loop 2\n"
        "ANIM_rotate_end\n"
        "TRIS 0 3\nANIM_end\n"
    )
    path = write("anim/loop.obj", text)
    obj = run_operator(path, import_animations=True)
    keyed = [o for o in bpy.context.scene.objects if o.get("xplane_animated")]
    assert len(keyed) == 1
    assert keyed[0]["xplane_loop"] == 2.0
    assert json.loads(obj["xplane_animation_warnings"]) == []


def test_animation_rig_detent_steps_keep_both_keys():
    # 0.10.0: duplicate dataref values (detent steps) keep both keys, on
    # distinct adjacent preview frames.  This test runs WITHOUT
    # XPlane2Blender, so there is no dataref F-curve — the roundtrip
    # test (exporter registered) verifies the exported step keys.  What
    # is checked here: the transform curves, the stored key tables, the
    # rest pose and the rig validator staying quiet.
    path = os.path.join(ROOT, "test", "synthetic", "detent.obj")
    obj = run_operator(path, import_animations=True)
    scene = bpy.context.scene
    keyed = [o for o in scene.objects if o.get("xplane_animated")]
    assert len(keyed) == 3, [o.name for o in keyed]
    by_kind = {}
    for empty in keyed:
        by_kind.setdefault(empty["xplane_node_kind"], []).append(empty)
    rot_detent = by_kind["keyed_rot"][0]
    trans_detent = by_kind["keyed_trans"][0]
    plain = by_kind["keyed_rot"][1]
    # Stored key tables keep the duplicate, in file order.
    assert [k[0] for k in json.loads(rot_detent["xplane_keys"])] == [-1.0, 1.0, 1.0]
    assert [k[1][0] for k in json.loads(rot_detent["xplane_keys"])] == [-16.26, 0.0, 16.26]
    assert [k[0] for k in json.loads(trans_detent["xplane_keys"])] == [-1.0, 1.0, 1.0]
    assert [k[0] for k in json.loads(plain["xplane_keys"])] == [-1.0, 1.0]
    # Rotate step: frames 0 (rest -8.13 deg), 1, 100 (0 deg), 101 (16.26 deg).
    rot_curve = rot_detent.animation_data.action.fcurves.find("rotation_axis_angle", index=0)
    assert [round(p.co[0]) for p in rot_curve.keyframe_points] == [0, 1, 100, 101]
    assert abs(rot_curve.evaluate(0) - math.radians(-8.13)) < 1e-6
    assert abs(rot_curve.evaluate(100) - 0.0) < 1e-9
    assert abs(rot_curve.evaluate(101) - math.radians(16.26)) < 1e-6
    # Translate step: same frames, different outputs at 100 and 101.
    # (The control is rebased onto its mesh, so the keyframe values are
    # shifted by a uniform delta — compare relative to the rest pose,
    # exactly like the roundtrip channel comparison does.)
    loc_curve = trans_detent.animation_data.action.fcurves.find("location", index=0)
    assert [round(p.co[0]) for p in loc_curve.keyframe_points] == [0, 1, 100, 101]
    rest = loc_curve.evaluate(0)
    assert abs((loc_curve.evaluate(100) - rest) - (-0.0122 + 0.03385)) < 1e-6
    assert abs((loc_curve.evaluate(101) - rest) - (0.0311 + 0.03385)) < 1e-6
    # The plain control sharing the dataref gains no step frame.
    plain_curve = plain.animation_data.action.fcurves.find("rotation_axis_angle", index=0)
    assert [round(p.co[0]) for p in plain_curve.keyframe_points] == [0, 1, 100]
    # The step pushes the preview past frame 100; the validator is quiet.
    assert obj["xplane_animation_preview_last_frame"] == 101.0
    assert json.loads(obj["xplane_animation_warnings"]) == []


def test_animation_rig_lights_created_and_parented():
    # 0.7.0: LIGHT_* lines become Blender LIGHT objects, parented under
    # the carrier Empty of their node, at the rest world position.  This
    # test runs WITHOUT XPlane2Blender, so data.xplane.* cannot be set —
    # the roundtrip test (which runs with the exporter) verifies the
    # re-emitted lines.  What is checked here: the objects, the parenting
    # and the local positions.
    text = HEADER
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\n"
    text += (
        "LIGHT_PARAM airplane_nav_left_size 1 2 3 0.50 -0.40\n"
        "LIGHT_NAMED test_lamp 2 0 0\n"
        "ANIM_begin\n"
        "ANIM_rotate_begin 0 0 1 sim/test/rudder\n"
        "ANIM_rotate_key 0 0\n"
        "ANIM_rotate_key 1 30\n"
        "ANIM_rotate_end\n"
        "LIGHT_PARAM airplane_strobe_dir 0 1 0 0 0 0 0 2 0.51 0 0 0.48\n"
        "TRIS 0 3\n"
        "ANIM_end\n"
    )
    path = write("anim/lights.obj", text)
    obj = run_operator(path, import_animations=True)
    scene = bpy.context.scene
    assert obj["xplane_lights"] == 3, obj.get("xplane_lights")
    lights = [o for o in scene.objects if o.type == "LIGHT"]
    assert len(lights) == 3, [o.name for o in lights]
    by_kind = {o["xplane_light_name"]: o for o in lights}
    assert sorted(by_kind) == [
        "airplane_nav_left_size", "airplane_strobe_dir", "test_lamp"]
    # Root-level lights sit under the rig root at their world position
    # (X (1,2,3) -> Blender (1,-3,2)).
    nav = by_kind["airplane_nav_left_size"]
    assert nav.parent is obj
    assert tuple(round(c, 5) for c in nav.location) == (1.0, -3.0, 2.0)
    lamp = by_kind["test_lamp"]
    assert lamp.parent is obj
    assert tuple(round(c, 5) for c in lamp.location) == (2.0, 0.0, 0.0)
    # The strobe sits under the rudder Empty (rest pose = identity, so
    # local == world: X (0,1,0) -> Blender (0,0,1)).
    keyed = [o for o in scene.objects if o.get("xplane_animated")]
    assert len(keyed) == 1
    strobe = by_kind["airplane_strobe_dir"]
    assert strobe.parent is keyed[0]
    assert tuple(round(c, 5) for c in strobe.location) == (0.0, 0.0, 1.0)
    assert json.loads(obj["xplane_animation_warnings"]) == []


def test_animation_rig_lights_only_file_imports():
    # 0.7.0: a file with LIGHT_* lines and no triangles imports in rig
    # mode as a lights rig (Empty root + LIGHT objects), instead of
    # raising "no importable triangles".
    text = HEADER
    text += (
        "LIGHT_PARAM airplane_nav_left_size -5.39 0.78 0.85 0.50 -0.40\n"
        "LIGHT_PARAM airplane_nav_right_size 5.42 0.78 0.85 0.50 0.40\n"
    )
    path = write("anim/lights_only.obj", text)
    obj = run_operator(path, import_animations=True)
    assert obj.type == "EMPTY"
    assert obj["xplane_lights"] == 2
    lights = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    assert len(lights) == 2
    assert all(o.parent is obj for o in lights)
    # Static mode keeps the error, with a hint to use the rig.
    try:
        run_operator(path)
    except AssertionError:
        raise
    except Exception as exc:
        assert "Automatic Configuration" in str(exc), str(exc)
    else:
        raise AssertionError("static import of a lights-only file should fail")


def test_animation_rig_light_level_splits_buckets():
    # 0.7.0: ATTR_light_level is per-batch state, so two triangles under
    # different levels (same carrier) become two bucket meshes, each
    # carrying its level index.  (data.xplane.lightLevel itself needs
    # XPlane2Blender; the roundtrip test verifies it on the KingAir.)
    text = HEADER
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\n"
    text += "VT 2 0 0 1 0 0 0 0\nVT 2 0 1 1 0 0 1 0\nVT 2 1 0 1 0 0 0 1\n"
    text += "IDX10 0 1 2 3 4 5\n"
    text += (
        "ATTR_light_level 0 0.5 sim/test/level_a\n"
        "TRIS 0 3\n"
        "ATTR_light_level 0 1 sim/test/level_b\n"
        "TRIS 3 3\n"
    )
    path = write("anim/light_level.obj", text)
    obj = run_operator(path, import_animations=True)
    assert obj["xplane_light_levels"] == 2
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert len(meshes) == 2, [o.name for o in meshes]
    assert sorted(o["xplane_light_level_index"] for o in meshes) == [0, 1]
    assert json.loads(obj["xplane_animation_warnings"]) == []
    # 0.7.0: each manipulator gets its own bucket mesh (manip lives on the
    # mesh object).  Five plates: command + push at root level, a derived
    # drag_axis under a keyed_trans node (2 keys, displacement (0.1,0,0)),
    # a derived drag_rotate under a keyed_rot node (axis Z, 0..90 deg,
    # pivot at the origin), and a device manipulator (verbatim carry).
    # This test runs WITHOUT XPlane2Blender, so the typed manip props
    # cannot be set — xplane_manip_type records "unavailable" and the
    # roundtrip test (which runs with the exporter) verifies the typed
    # values.  What is checked here: the bucket split, the parenting and
    # the per-mesh manip index.
    text = HEADER
    for plate in range(5):
        x = plate * 2
        text += (f"VT {x} 0 0 1 0 0 0 0\nVT {x} 0 1 1 0 0 1 0\n"
                 f"VT {x} 1 0 1 0 0 0 1\n")
    text += "IDX10 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14\n"
    text += (
        "ATTR_manip_command hand sim/test/cmd Push it\n"
        "TRIS 0 3\n"
        "ATTR_manip_push hand 0 1 sim/test/push\n"
        "TRIS 3 3\n"
        "ANIM_begin\n"
        "ANIM_trans_begin sim/test/drag\n"
        "ANIM_trans_key 0 0 0 0\n"
        "ANIM_trans_key 1 0.1 0 0\n"
        "ANIM_trans_end\n"
        "ATTR_manip_drag_axis hand 0.1 0 0 0 1 sim/test/drag Drag me\n"
        "TRIS 6 3\n"
        "ANIM_end\n"
        "ANIM_begin\n"
        "ANIM_rotate_begin 0 0 1 sim/test/rot\n"
        "ANIM_rotate_key 0 0\n"
        "ANIM_rotate_key 1 90\n"
        "ANIM_rotate_end\n"
        "ATTR_manip_drag_rotate hand 0 0 0 0 0 1 0 90 0 0 1 0 0 sim/test/rot none Lever\n"
        "TRIS 9 3\n"
        "ANIM_end\n"
        "ATTR_manip_device some_plugin 1 2 3\n"
        "TRIS 12 3\n"
    )
    path = write("anim/manip.obj", text)
    obj = run_operator(path, import_animations=True)
    scene = bpy.context.scene
    assert obj["xplane_manipulators"] == 5, obj.get("xplane_manipulators")
    assert obj["xplane_animated_nodes"] == 2
    meshes = [o for o in scene.objects if o.type == "MESH"]
    assert len(meshes) == 5, [o.name for o in meshes]
    by_manip = {o["xplane_manip_index"]: o for o in meshes}
    assert sorted(by_manip) == [0, 1, 2, 3, 4], sorted(by_manip)
    # The root-level command plate is the root mesh; the push and device
    # plates are second root-level buckets parented under it; the drag
    # plates sit under their keyed Empties.
    assert by_manip[0] is obj
    assert by_manip[1].parent is obj
    assert by_manip[4].parent is obj
    keyed = {o["xplane_dataref"]: o for o in scene.objects if o.get("xplane_animated")}
    assert by_manip[2].parent is keyed["sim/test/drag"]
    assert by_manip[3].parent is keyed["sim/test/rot"]
    # Without XPlane2Blender the typed props are unavailable — recorded,
    # not silently skipped.
    assert all(o["xplane_manip_type"] == "unavailable" for o in by_manip.values())
    assert json.loads(obj["xplane_animation_warnings"]) == []


# ---------------------------------------------------------------------------
# 0.8.0: collections, automatic identification, .acf import
# ---------------------------------------------------------------------------

def _real_model_path(*parts):
    """Real test model, resolved like the parser tests do."""
    env = os.environ.get("XP_TEST_MODELS")
    if env:
        path = os.path.join(env, *parts)
        if os.path.isfile(path):
            return path
    path = os.path.join(ROOT, "test", "models", *parts)
    if os.path.isfile(path):
        return path
    # Optional native X-Plane 11 installation instead of flattened VM fixtures.
    aircraft = os.environ.get("XP11_AIRCRAFT")
    if aircraft and len(parts) == 2:
        from pathlib import Path
        folders = {"KingAir-C90B": "KingAir C90B", "Cessna-172SP": "Cessna 172SP",
                   "Baron-B58": "Baron B58", "SF-50": "Cirrus SF-50"}
        folder, filename = parts
        base = Path(aircraft) / folders.get(folder, folder) / "objects"
        return next((str(p) for p in base.rglob(filename) if p.is_file()), None)
    return None


def _real_aircraft_acf():
    env = os.environ.get("XP_C172_DIR")
    if env:
        path = os.path.join(env, "Cessna_172SP.acf")
        if os.path.isfile(path):
            return path
    path = os.path.join(ROOT, "test", "aircraft", "Cessna-172SP",
                        "Cessna_172SP.acf")
    if os.path.isfile(path):
        return path
    return None


def _find_layer_collection(layer_collection, name):
    if layer_collection.name == name:
        return layer_collection
    for child in layer_collection.children:
        found = _find_layer_collection(child, name)
        if found is not None:
            return found
    return None


def _auto_props(obj):
    return {
        "on": bool(obj.get("xplane_auto_identification", False)),
        "rig": bool(obj.get("xplane_auto_rig", False)),
        "cockpit": bool(obj.get("xplane_auto_cockpit", False)),
        "pose": obj.get("xplane_auto_pose", ""),
    }


def test_collections_layout_single_obj():
    path = write("coll/quad.obj", quad_source())
    obj = run_operator(path)
    scene = bpy.context.scene
    parent = bpy.data.collections.get("quad")
    assert parent is not None, "parent collection <stem> missing"
    assert parent.name in scene.collection.children
    child = bpy.data.collections.get("quad.obj")
    assert child is not None, "OBJ collection <file>.obj missing"
    assert child.name in parent.children
    assert obj.name in child.objects, "imported object not in the OBJ collection"
    # The object must not be linked anywhere else.
    assert [c.name for c in obj.users_collection] == ["quad.obj"]


def test_collections_layout_rig():
    # Rig structure unchanged, only relocated inside the OBJ collection.
    path = write("coll/rig.obj", animated_source())
    obj = run_operator(path, import_animations=True)
    child = bpy.data.collections.get("rig.obj")
    assert child is not None
    scene = bpy.context.scene
    keyed = [o for o in scene.objects if o.get("xplane_animated")]
    assert len(keyed) == 2, [o.name for o in keyed]
    assert all(o.name in child.objects for o in keyed), "rig empties outside OBJ collection"
    assert obj.name in child.objects


def test_auto_detection_real_files():
    # DETECTION-DESIGN.md §2 expected outcomes, checked on the real files.
    cases = [
        # (relative model path, rig, cockpit, pose, animated nodes, lights, light-level records)
        ("Cessna-172SP/cockpit_panel.obj", True, True, "native", 21, 0, 6),
        ("Cessna-172SP/cockpit_1.obj", True, True, "native", 4, 0, 2),
        ("Cessna-172SP/gear.obj", True, True, "native", 13, 0, 0),
        ("Cessna-172SP/lights.obj", True, False, "native", 1, 19, 0),
        ("KingAir-C90B/C90B_cockpit2.obj", True, True, "native", 100, 0, 40),
        ("Baron-B58/B58_cabin.obj", True, False, "native", 4, 1, 0),
        ("Baron-B58/B58_panelback.obj", True, True, "native", 1, 0, 4),
        ("SF-50/gear.obj", True, False, "native", 32, 0, 0),
        ("SF-50/fuse.obj", True, False, "native", 9, 0, 1),
        ("SF-50/wing.obj", True, False, "native", 6, 0, 6),
    ]
    for rel, rig, cockpit, pose, animated, lights, levels in cases:
        path = _real_model_path(*rel.split("/"))
        if path is None:
            raise SkipTest("missing model: " + rel)
        obj = run_operator(path, automatic_identification=True)
        props = _auto_props(obj)
        assert props["on"], rel
        assert props["rig"] == rig, (rel, props)
        assert props["cockpit"] == cockpit, (rel, props)
        assert props["pose"] == pose, (rel, props)
        assert obj["xplane_animated_nodes"] == animated, (rel, obj["xplane_animated_nodes"])
        assert obj["xplane_lights"] == lights, (rel, obj["xplane_lights"])
        assert obj["xplane_light_levels"] == levels, (rel, obj["xplane_light_levels"])


def test_auto_off_manual_options():
    # Auto OFF: 0.7.0 manual behaviour, only xplane_auto_identification = False.
    path = _real_model_path("Cessna-172SP", "cockpit_panel.obj")
    if path is None:
        raise SkipTest("Cessna cockpit_panel.obj missing")
    obj = run_operator(path, automatic_identification=False)
    assert obj["xplane_auto_identification"] is False
    assert "xplane_auto_rig" not in obj
    assert obj.type == "MESH", "manual default import should stay static"
    # The static "dropped" report line now mentions light levels (code
    # review; the operator report text is not captured by this harness).


def test_auto_dataref_only_still_errors():
    # E5: keyed blocks but no triangles, lights or manipulators — the
    # detector reports rig content, but the importer still errors (a rig
    # with no meshes and no lights is not an import), exactly as 0.7.0.
    text = HEADER
    text += ("ANIM_begin\nANIM_rotate_begin 1 0 0 sim/test/only\n"
             "ANIM_rotate_key 0 0\nANIM_rotate_key 1 45\nANIM_rotate_end\n"
             "ANIM_end\n")
    path = write("auto/dataref_only.obj", text)
    clear_scene()
    try:
        bpy.ops.import_scene.xplane_obj(
            filepath=path, automatic_identification=True)
    except RuntimeError as exc:
        assert "no importable triangles" in str(exc), str(exc)
    else:
        raise AssertionError("operator did not fail on a dataref-only file")
    assert "dataref_only" not in bpy.data.collections


def test_auto_lights_only_imports():
    path = _real_model_path("Cessna-172SP", "lights.obj")
    if path is None:
        raise SkipTest("Cessna lights.obj missing")
    obj = run_operator(path, automatic_identification=True)
    props = _auto_props(obj)
    assert props["rig"] and not props["cockpit"] and props["pose"] == "native"
    assert obj["xplane_lights"] == 19
    assert obj["xplane_animated_nodes"] == 1


def test_auto_report_lines():
    from xplane_obj_importer.blender_import import _auto_report_lines
    from xplane_obj_importer.parser import _detect_import_settings, parse_xplane_obj
    path = _real_model_path("Cessna-172SP", "cockpit_panel.obj")
    if path is None:
        raise SkipTest("Cessna cockpit_panel.obj missing")
    parsed = parse_xplane_obj(path, collect_animations=True, native_rest=True)
    detection = _detect_import_settings(parsed, path)
    lines = _auto_report_lines(detection)
    assert lines[0] == (
        "Automatic identification: rig (21 keyed nodes, 7 show/hide rules, "
        "6 light levels) · cockpit layer (filename 'cockpit_panel' + TEXTURE "
        "'cockpit.png') · 6 light levels · pose: native (frame 0 = dataref 0)"), lines[0]
    assert any("filename only" in line for line in lines[1:]), lines
    assert _auto_report_lines(None) == [
        "Automatic identification: off (manual options used)"]


def _write_synth_aircraft():
    """A tiny fake aircraft folder: 3 OBJs, one duplicated slot, one wreckage
    slot, one missing file, one Lancair-style offset slot, one hide dataref."""
    base = os.path.join(TMP, "synth_acf")
    os.makedirs(os.path.join(base, "objects"), exist_ok=True)
    quad = quad_source()
    with open(os.path.join(base, "objects", "a.obj"), "w") as handle:
        handle.write(quad)
    with open(os.path.join(base, "objects", "b.obj"), "w") as handle:
        handle.write(quad)
    with open(os.path.join(base, "objects", "c.obj"), "w") as handle:
        handle.write(quad)
    with open(os.path.join(base, "objects", "w.obj"), "w") as handle:
        handle.write(quad)
    acf = (
        "A\n1100\nACF\n\n"
        "P _obja/count 6\n"
        "P _obja/0/_v10_att_file_stl objects/c.obj\n"
        "P _obja/0/_obj_flags 4109\n"
        "P _obja/1/_v10_att_file_stl objects/a.obj\n"
        "P _obja/1/_obj_flags 64\n"
        "P _obja/1/_obj_hide_dataref sim/test/hide\n"
        "P _obja/2/_v10_att_file_stl objects/a.obj\n"
        "P _obja/2/_obj_flags 64\n"
        "P _obja/3/_v10_att_file_stl objects/w.obj\n"
        "P _obja/3/_obj_flags 528\n"
        "P _obja/4/_v10_att_file_stl objects/missing.obj\n"
        "P _obja/4/_obj_flags 64\n"
        "P _obja/5/_v10_att_file_stl objects/b.obj\n"
        "P _obja/5/_obj_flags 64\n"
        "P _obja/5/_v10_att_x_acf_prt_ref 0.0\n"
        "P _obja/5/_v10_att_y_acf_prt_ref -4.4\n"
        "P _obja/5/_v10_att_z_acf_prt_ref 14.6\n"
        "P _lite/count 1\n"
        "P _part/count 1\n"
    )
    path = os.path.join(base, "synth_acf.acf")
    with open(path, "w") as handle:
        handle.write(acf)
    return path


def _run_acf(path, **kwargs):
    kwargs.setdefault("automatic_identification", True)
    clear_scene()
    result = bpy.ops.import_scene.xplane_acf(filepath=path, **kwargs)
    assert result == {"FINISHED"}, f"acf operator returned {result}"
    return result


def test_hidden_manip_click_spot_imported_as_nodraw():
    # 0.10.0 (ERROR-HUNT #1): a manipulator on ATTR_draw_disable
    # triangles is a click-spot — it is imported as a no-draw mesh
    # (hidden in the viewport) instead of being silently lost, and the
    # report says so.  This test runs WITHOUT XPlane2Blender, so the
    # material draw=False flag and the typed manipulator are verified
    # by the C90B_cockpit roundtrip instead.
    text = HEADER
    text += ("VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\n"
             "VT 2 0 0 1 0 0 0 0\nVT 2 0 1 1 0 0 1 0\nVT 2 1 0 1 0 0 0 1\n"
             "IDX10 0 1 2 3 4 5\n")
    text += "ATTR_manip_command hand sim/test/cmd1 Do one\nTRIS 0 3\n"
    text += "ATTR_draw_disable\n"
    text += "ATTR_manip_push hand 0 1 sim/test/push2\nTRIS 3 3\n"
    text += "ATTR_draw_enable\n"
    path = write("anim/hidden_clickspot.obj", text)
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        obj = run_operator(path, import_animations=True)
    scene = bpy.context.scene
    meshes = [o for o in scene.objects if o.type == "MESH"]
    assert len(meshes) == 2, [o.name for o in meshes]
    nodraw = [o for o in meshes if o.get("xplane_draw_disabled")]
    assert len(nodraw) == 1, [o.name for o in meshes]
    spot = nodraw[0]
    assert spot.name.endswith("_nodraw"), spot.name
    # Deliberately NOT hidden in the viewport: XPlane2Blender exports a
    # hidden mesh's animation only (export_animation_only), so hiding
    # the click-spots would lose their triangles on re-export.
    assert not spot.hide_viewport
    assert spot["xplane_manip_index"] == 1
    drawn = [o for o in meshes if not o.get("xplane_draw_disabled")]
    assert len(drawn) == 1
    assert not drawn[0].hide_viewport
    assert drawn[0]["xplane_manip_index"] == 0
    assert obj["xplane_manipulators"] == 2
    assert "hidden click-spot triangles imported as no-draw" in buf.getvalue()


def test_magnet_and_solid_camera_import():
    # 0.10.0 (ERROR-HUNT #2/#3): MAGNET lines become marker Empties when
    # XPlane2Blender is unavailable (this test runs without it), and
    # ATTR_solid_camera survives as material state in the parse.  The
    # native magnet Empty and the re-export are verified by the
    # magnet.obj roundtrip instead.
    import contextlib
    import io
    path = os.path.join(ROOT, "test", "synthetic", "magnet.obj")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        obj = run_operator(path, import_animations=True)
    out = buf.getvalue()
    assert "magnets: 1 MAGNET record(s)" in out, out
    assert "reference marker only" in out, out
    markers = [o for o in bpy.context.scene.objects
               if o.get("xplane_magnet_name") == "magnet"]
    assert len(markers) == 1, [o.name for o in markers]
    marker = markers[0]
    assert marker.empty_display_type == "SPHERE"
    assert marker["xplane_magnet_type"] == "xpad"
    # MAGNET 1.0 2.0 3.0 in X-Plane space -> Blender (1, -3, 2).
    assert abs(marker.location.x - 1.0) < 1e-6
    assert abs(marker.location.y - (-3.0)) < 1e-6
    assert abs(marker.location.z - 2.0) < 1e-6
    from xplane_obj_importer.parser import parse_xplane_obj
    parsed = parse_xplane_obj(path, collect_animations=True)
    solid = [s for s in parsed.material_specs if s.solid_camera]
    assert len(solid) == 1, [s.solid_camera for s in parsed.material_specs]
    assert len(parsed.magnets) == 1
    assert parsed.magnets[0].direction == (10.0, 20.0, 30.0)


def test_particles_fallback_markers_without_xp2b():
    # 0.10.0 (PARTICLE-DESIGN §5.3): without XPlane2Blender (this suite
    # runs without it) the B738 particles.obj imports as 13 reference
    # markers + one warning, never as native emitters.  The native path
    # is verified by the particles.obj roundtrips.
    import contextlib
    import io
    path = os.path.join(os.environ.get("XP11_AIRCRAFT") or os.path.join(ROOT, "aircraft"), "Boeing B737-800", "objects",
                        "particles", "particles.obj")
    if not os.path.exists(path):
        raise SkipTest("B738 particles.obj not found")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        obj = run_operator(path, import_animations=True)
    out = buf.getvalue()
    assert "emitters: 13 particle emitter marker(s) only" in out, out
    assert "reference markers only" in out, out
    markers = [o for o in bpy.context.scene.objects
               if o.get("xplane_emitter_name")]
    assert len(markers) == 13, [o.name for o in markers]
    assert all(o.empty_display_type == "SPHERE" for o in markers)
    assert obj["xplane_emitters"] == 13
    # The deepest emitter (wingtip_vortex_L) parents under a carrier
    # whose ancestry carries the wing-flex dataref.
    vortex = [o for o in markers
              if o.get("xplane_emitter_name") == "wingtip_vortex_L"]
    assert len(vortex) == 1
    chain = []
    parent = vortex[0].parent
    while parent is not None:
        chain.append(parent.get("xplane_dataref", ""))
        parent = parent.parent
    assert "sim/flightmodel2/wing/flap2_deg[2]" in chain, chain
    assert "sim/flightmodel2/wing/wing_tip_deflection_deg[2]" in chain, chain


def test_acf_synthetic_import():
    path = _write_synth_aircraft()
    _run_acf(path, place_by_acf_offsets=False)
    scene = bpy.context.scene
    aircraft = bpy.data.collections.get("synth_acf")
    assert aircraft is not None, "aircraft parent collection missing"
    assert aircraft.name in scene.collection.children
    assert aircraft["xplane_acf_source"] == "synth_acf.acf"
    for name in ("a.obj", "b.obj", "c.obj"):
        assert bpy.data.collections.get(name) is not None, name
        assert name in aircraft.children, name
    # Dedupe: a.obj in slots 1 and 2 -> one collection, both slots recorded.
    a_coll = bpy.data.collections["a.obj"]
    assert json.loads(a_coll["xplane_acf_slots"]) == [1, 2]
    assert a_coll["xplane_acf_slot"] == 1
    assert a_coll["xplane_acf_hide_dataref"] == "sim/test/hide"
    # Cockpit slot 0: green tag on the OBJ collection.
    assert bpy.data.collections["c.obj"].color_tag == "COLOR_04"
    assert bpy.data.collections.get("Wreckage") is None
    assert bpy.data.collections.get("w.obj") is None
    assert bpy.data.collections.get("missing.obj") is None
    assert len([o for o in bpy.data.objects if o.type == "MESH"]) == 3
    # Placement OFF: b.obj header stays at the OBJ origin.
    b_obj = next(o for o in bpy.data.objects if o.name == "b")
    assert tuple(b_obj.location) == (0.0, 0.0, 0.0), b_obj.location


def test_acf_placement_and_clear():
    from xplane_obj_importer.blender_import import _clear_acf_placement
    path = _write_synth_aircraft()
    _run_acf(path, place_by_acf_offsets=True)
    b_obj = next(o for o in bpy.data.objects if o.name == "b")
    # Lancair-style offset (0, -4.4, 14.6) ft -> Blender (0, -4.45008, -1.34112).
    assert abs(b_obj.location.x - 0.0) < 1e-6
    assert abs(b_obj.location.y - (-4.45008)) < 1e-6, b_obj.location
    assert abs(b_obj.location.z - (-1.34112)) < 1e-6, b_obj.location
    assert list(b_obj["xplane_acf_prt_ref"]) == [0.0, -4.4, 14.6, 0.0, 0.0, 0.0]
    assert b_obj["xplane_acf_source"] == "synth_acf.acf"
    # Exactly clearable: location back to the origin, tags gone.
    assert _clear_acf_placement(b_obj) is True
    assert tuple(b_obj.location) == (0.0, 0.0, 0.0), b_obj.location
    assert "xplane_acf_prt_ref" not in b_obj
    assert "xplane_acf_source" not in b_obj
    assert _clear_acf_placement(b_obj) is False


def test_acf_wreckage_always_skipped():
    assert "include_wreckage" not in bpy.ops.import_scene.xplane_acf.get_rna_type().properties
    _run_acf(_write_synth_aircraft(), include_unreferenced=False)
    assert bpy.data.collections.get("Wreckage") is None
    assert bpy.data.collections.get("w.obj") is None
    assert bpy.data.collections.get("a.obj") is not None


def test_acf_real_c172():
    acf_path = _real_aircraft_acf()
    if acf_path is None:
        raise SkipTest("real Cessna_172SP.acf not found")
    _run_acf(acf_path, place_by_acf_offsets=False)
    scene = bpy.context.scene
    aircraft = bpy.data.collections.get("Cessna_172SP")
    assert aircraft is not None
    assert bpy.data.collections.get("Wreckage") is None
    referenced = [c for c in aircraft.children if c.get("xplane_acf_slot", -1) >= 0]
    assert len(referenced) == 35, [c.name for c in referenced]
    # Dedupe: slots 0 and 39 attach the same cockpit file, both flags kept.
    cockpit = bpy.data.collections.get("Cessna_172SP_cockpit.obj")
    assert cockpit is not None, "cockpit collection missing"
    assert json.loads(cockpit["xplane_acf_slots"]) == [0, 39]
    assert cockpit["xplane_acf_flags"] == 6157
    assert cockpit.color_tag == "COLOR_04"
    from xplane_obj_importer.parser import parse_acf
    acf = parse_acf(acf_path)
    assert bpy.data.collections.get(acf.slots[6].raw_path) is not None
    hidden = {c.name for c in referenced if "xplane_acf_hide_dataref" in c}
    assert hidden == {os.path.basename(s.resolved_path) for s in acf.slots
                      if s.hide_dataref and not s.is_wreckage}
    # Channel counts per OBJ match the single-file roundtrip counts.  The
    # rig root is the first mesh bucket (e.g. 'cockpit_1_ll0'), so find it
    # via its OBJ collection, not by name.
    def _acf_root(collection_name):
        coll = bpy.data.collections[collection_name]
        roots = [o for o in coll.objects if o.get("xplane_animation_import")]
        assert len(roots) == 1, (collection_name, [o.name for o in roots])
        return roots[0]
    assert _acf_root("cockpit_1.obj")["xplane_animated_nodes"] == 4
    assert _acf_root("lights.obj")["xplane_lights"] == 19
    assert _acf_root("gear.obj")["xplane_animated_nodes"] == 13


def _real_acf_path(filename, aircraft_folder):
    """A Laminar .acf: XP_C172_DIR's parent, the VM assembly, or the
    Windows X-Plane 11 install (PC).  None when unavailable."""
    candidates = []
    c172_dir = os.environ.get("XP_C172_DIR", "")
    if c172_dir:
        candidates.append(os.path.join(
            os.path.dirname(c172_dir), aircraft_folder, filename))
    candidates.append(os.path.join(
        ROOT, "aircraft", aircraft_folder, filename))
    candidates.append(os.path.join(
        r"D:\SteamLibrary\steamapps\common\X-Plane 11\Aircraft"
        r"\Laminar Research", aircraft_folder, filename))
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _particles_source():
    return (
        HEADER
        + "TEXTURE\twhite.png\n"
        + "POINT_COUNTS\t0\t0\t0\t0\n"
        + "PARTICLE_SYSTEM\taircraft_particles.pss\n"
        + "ANIM_begin\n"
        + "EMITTER\tapu_effects\t0.0\t0.77\t37.63\t0\t0\t0\t0\n"
        + "ANIM_trans\t-4.5\t-1.0\t-13.0\tsim/flightmodel/position/local_x\n"
        + "ANIM_trans_begin\n"
        + "EMITTER\tengine_inlet_cond\t-0.3493\t-1.0753\t-3.4816\t0\t0\t0\t0\n"
        + "ANIM_trans_end\n"
        + "ANIM_end\n"
    )


def test_particles_single_import_markers():
    # 0.8.1: a zero-triangle particles file imports in auto mode as
    # emitter markers (no mesh), with the reason visible in the props.
    path = write("particles/particles.obj", _particles_source())
    obj = run_operator(path, automatic_identification=True)
    assert obj["xplane_emitters"] == 2, obj.get("xplane_emitters")
    assert obj["xplane_particle_system"] == "aircraft_particles.pss"
    markers = [o for o in bpy.data.objects
               if o.get("xplane_emitter_name")]
    assert len(markers) == 2, [o.name for o in markers]
    names = sorted(o["xplane_emitter_name"] for o in markers)
    assert names == ["apu_effects", "engine_inlet_cond"], names
    assert all(o.type == "EMPTY" for o in markers)
    assert not [o for o in bpy.data.objects if o.type == "MESH"]
    # Static mode still fails, but the error names the emitters.
    clear_scene()
    try:
        bpy.ops.import_scene.xplane_obj(
            filepath=path, automatic_identification=False)
    except Exception as exc:
        assert "emitter" in str(exc), str(exc)
    else:
        raise AssertionError("static import of particles.obj must fail")


def test_acf_g1000_hidden_cockpit_retry():
    # 0.8.1: the G1000 .acf slot 0 (../Cessna_172SP_G1000_cockpit.obj)
    # failed in 0.8.0 — not a path bug: all 6,518 of its triangles are
    # ATTR_draw_disable.  The .acf operator retries with hidden geometry.
    acf_path = _real_acf_path("Cessna_172SP_G1000.acf", "Cessna 172SP")
    if acf_path is None:
        raise SkipTest("real Cessna_172SP_G1000.acf not found")
    _run_acf(acf_path)
    aircraft = bpy.data.collections.get("Cessna_172SP_G1000")
    assert aircraft is not None
    cockpit = bpy.data.collections.get("Cessna_172SP_G1000_cockpit.obj")
    assert cockpit is not None, "slot 0 cockpit collection missing"
    roots = [o for o in cockpit.objects if o.get("xplane_animation_import")]
    assert len(roots) == 1, [o.name for o in roots]
    root = roots[0]
    # The 6,518 triangles are split across the rig's mesh buckets (one
    # per animated node); the root mesh holds only the root bucket.
    total = sum(int(o.get("xplane_triangle_count", 0))
                for o in cockpit.objects if o.type == "MESH")
    assert total == 6518, total
    assert root["xplane_manipulators"] == 162, root["xplane_manipulators"]
    assert root["xplane_hidden_included"] is True
    from xplane_obj_importer.parser import parse_acf, ACF_FLAG_WRECKAGE
    acf = parse_acf(acf_path)
    assert bpy.data.collections.get("Wreckage") is None
    assert {c.name for c in aircraft.children if c.get("xplane_acf_slot", -1) >= 0} == {
        os.path.basename(s.resolved_path) for s in acf.unique_slots
        if not acf.combined_flags(s.resolved_path) & ACF_FLAG_WRECKAGE}
    # 8 _lite lights as reference-only Blender lights.
    acf_lights = bpy.data.collections.get("ACF Lights")
    assert acf_lights is not None and acf_lights.name in aircraft.children
    lights = [o for o in acf_lights.objects if o.type == "LIGHT"]
    assert len(lights) == 8, [o.name for o in lights]
    landing = [o for o in lights if o.get("xplane_acf_lite_type") == "landing"]
    assert len(landing) == 1
    # _lite/0: x=-8.8 ft, y=2.7 ft, z=2.2 ft -> Blender metres (x, -z, y).
    assert abs(landing[0].location.x - (-8.8 * 0.3048)) < 1e-4
    assert abs(landing[0].location.y - (-2.2 * 0.3048)) < 1e-4
    assert abs(landing[0].location.z - (2.7 * 0.3048)) < 1e-4
    assert landing[0].data.type == "SPOT"


def test_acf_b738_particles_and_lite():
    # 0.8.1: b738.acf slot 33 particles.obj imports as emitter markers
    # (not "failed"), and the single _lite light is imported.
    acf_path = _real_acf_path("b738.acf", "Boeing B737-800")
    if acf_path is None:
        raise SkipTest("real b738.acf not found")
    _run_acf(acf_path)
    aircraft = bpy.data.collections.get("b738")
    assert aircraft is not None
    particles = bpy.data.collections.get("particles.obj")
    assert particles is not None, "particles.obj collection missing"
    roots = [o for o in particles.objects if o.get("xplane_animation_import")]
    assert len(roots) == 1, [o.name for o in roots]
    assert roots[0]["xplane_triangle_count"] == 0
    assert roots[0]["xplane_emitters"] == 13, roots[0].get("xplane_emitters")
    markers = [o for o in particles.objects
               if o.get("xplane_emitter_name")]
    assert len(markers) == 13, [o.name for o in markers]
    assert not [o for o in particles.objects if o.type == "MESH"]
    acf_lights = bpy.data.collections.get("ACF Lights")
    assert acf_lights is not None and acf_lights.name in aircraft.children
    lights = [o for o in acf_lights.objects if o.type == "LIGHT"]
    assert len(lights) == 1, [o.name for o in lights]
    assert lights[0].get("xplane_acf_lite_type") == "landing"
    assert lights[0].data.type == "SPOT"
    # The _lite light is reference-only: never inside an OBJ collection.
    assert lights[0].users_collection[0].name == "ACF Lights"


def test_acf_lite_synthetic():
    # 0.8.1: _lite entries become SPOT/POINT lights in "ACF Lights" with
    # the right positions and types; other sections stay ignored.
    base = os.path.join(TMP, "synth_lite")
    os.makedirs(os.path.join(base, "objects"), exist_ok=True)
    with open(os.path.join(base, "objects", "a.obj"), "w") as handle:
        handle.write(quad_source())
    acf = (
        "A\n1100\nACF\n\n"
        "P _obja/count 1\n"
        "P _obja/0/_v10_att_file_stl objects/a.obj\n"
        "P _obja/0/_obj_flags 64\n"
        "P _lite/count 2\n"
        "P _lite/0/_lite_type landing\n"
        "P _lite/0/_rgb/0 1.0\nP _lite/0/_rgb/1 0.8\nP _lite/0/_rgb/2 0.7\n"
        "P _lite/0/_v10_att_x_acf_prt_ref 0.0\n"
        "P _lite/0/_v10_att_y_acf_prt_ref -7.9\n"
        "P _lite/0/_v10_att_z_acf_prt_ref 49.8\n"
        "P _lite/0/_v10_att_the_ref -3.0\n"
        "P _lite/0/_width 54.0\nP _lite/0/_dist 201.0\n"
        "P _lite/1/_lite_type strobe\n"
        "P _lite/1/_v10_att_x_acf_prt_ref 1.0\n"
        "P _lite/1/_v10_att_y_acf_prt_ref 2.0\n"
        "P _lite/1/_v10_att_z_acf_prt_ref 3.0\n"
    )
    path = os.path.join(base, "synth_lite.acf")
    with open(path, "w") as handle:
        handle.write(acf)
    _run_acf(path, place_by_acf_offsets=False)
    aircraft = bpy.data.collections.get("synth_lite")
    assert aircraft is not None
    acf_lights = bpy.data.collections.get("ACF Lights")
    assert acf_lights is not None and acf_lights.name in aircraft.children
    lights = sorted(acf_lights.objects, key=lambda o: o["xplane_acf_lite_index"])
    assert len(lights) == 2
    landing, strobe = lights
    assert landing.data.type == "SPOT"
    assert strobe.data.type == "POINT"
    assert abs(landing.data.spot_size - math.radians(54.0)) < 1e-6
    assert tuple(round(c, 4) for c in landing.data.color) == (1.0, 0.8, 0.7)
    # Position: (0, -7.9, 49.8) ft -> Blender (0, -49.8, -7.9) * 0.3048.
    assert abs(landing.location.x - 0.0) < 1e-6
    assert abs(landing.location.y - (-49.8 * 0.3048)) < 1e-4
    assert abs(landing.location.z - (-7.9 * 0.3048)) < 1e-4
    assert landing["xplane_acf_lite"] is True
    assert landing["xplane_acf_lite_index"] == 0
    assert strobe["xplane_acf_lite_index"] == 1
    # No OBJ collection contains a light.
    assert not [o for o in bpy.data.collections["a.obj"].objects
                if o.type == "LIGHT"]


def test_acf_placement_on_by_default_and_no_clear_operator():
    # 0.9.0: placement is ON by default AND exposed as a checkbox in the
    # .acf import dialog (default True); the standalone "Clear X-Plane
    # .acf Placement" operator is gone from the UI — the user clicked it
    # on the Cirrus, nothing changed, it only polluted the menu.
    # Clearing stays available as the internal _clear_acf_placement()
    # function (tested in test_acf_placement_and_clear above).
    from xplane_obj_importer.blender_import import _clear_acf_placement
    # The dialog checkbox exists and defaults to ON (the operator's own
    # RNA properties; the class bl_rna only carries the base Operator).
    prop = bpy.ops.import_scene.xplane_acf.get_rna_type().properties[
        "place_by_acf_offsets"]
    assert prop.default is True, prop.default
    assert prop.name == "Apply ACF Placement"
    # The operator class is not registered anywhere (bpy.ops resolves
    # names lazily, so hasattr on bpy.ops is always true — check the
    # registered type instead).
    assert not hasattr(bpy.types, "IMPORT_SCENE_OT_xplane_acf_clear_placement")
    try:
        bpy.ops.import_scene.xplane_acf_clear_placement()
    except (AttributeError, RuntimeError):
        pass  # not found: exactly what 0.9.0 wants
    else:
        raise AssertionError("clear-placement operator still registered")
    path = _write_synth_aircraft()
    _run_acf(path)  # no place_by_acf_offsets kwarg: default must be True
    b_obj = next(o for o in bpy.data.objects if o.name == "b")
    assert abs(b_obj.location.y - (-4.45008)) < 1e-6, b_obj.location
    assert abs(b_obj.location.z - (-1.34112)) < 1e-6, b_obj.location
    assert list(b_obj["xplane_acf_prt_ref"]) == [0.0, -4.4, 14.6, 0.0, 0.0, 0.0]
    # The internal function still clears it, exactly.
    assert _clear_acf_placement(b_obj) is True
    assert tuple(b_obj.location) == (0.0, 0.0, 0.0), b_obj.location
    assert "xplane_acf_prt_ref" not in b_obj
    assert "xplane_acf_source" not in b_obj
    assert _clear_acf_placement(b_obj) is False


def test_import_file_progress_callback():
    # 0.8.1: the progress callback reports increasing fractions and ends
    # at 1.0, so a large file keeps the UI moving.
    from xplane_obj_importer.blender_import import import_file
    path = write("progress/big.obj", quad_source())
    seen = []
    clear_scene()
    import_file(bpy.context, path, progress=lambda frac: seen.append(frac))
    assert seen, "progress callback never called"
    assert seen[-1] == 1.0, seen[-1]
    assert all(a <= b for a, b in zip(seen, seen[1:])), seen


# ---------------------------------------------------------------------------
# 0.9.0: rebase, light/emitter placement, warnings (the root stays at
# the OBJ datum — DESIGN-0.9 §2.2 reverted before delivery)
# ---------------------------------------------------------------------------

def _world_bbox_centre(obj):
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    return Vector(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                   (min(zs) + max(zs)) / 2))


def test_rig_rebase_moves_trans_controls_onto_meshes():
    # 0.9.0 (DESIGN-0.9 §2.1): a translation-only control whose rest
    # position is far from the mesh it controls is rebased onto the
    # mesh's bbox centre; its children keep their world transforms, so
    # the posed geometry is unchanged at every frame.
    path = write("anim/rebase.obj", animated_source())
    run_operator(path)
    rest_pts = world_corner_points()
    run_operator(path, evaluate_keyframes=True, animation_value=1.0)
    max_pts = world_corner_points()
    run_operator(path, evaluate_keyframes=True, animation_value=0.0)
    min_pts = world_corner_points()
    obj = run_operator(path, import_animations=True)
    scene = bpy.context.scene
    assert obj["xplane_rebased_controls"] == 1, obj.get("xplane_rebased_controls")
    rebased = json.loads(obj["xplane_rebased_control_names"])
    assert len(rebased) == 1 and "trans" in rebased[0], rebased
    trans_empty = next(e for e in scene.objects if e.get("xplane_animated")
                       and e["xplane_node_kind"] == "keyed_trans")
    assert trans_empty.name == rebased[0]
    # The Empty now sits exactly on its mesh's bbox centre (the audit's
    # WRONG-BASE check), at rest pose.
    mesh = next(o for o in scene.objects if o.type == "MESH"
                and o.parent is trans_empty)
    scene.frame_set(0)
    bpy.context.view_layer.update()
    centre = _world_bbox_centre(mesh)
    assert (trans_empty.matrix_world.translation - centre).length < 1e-4, (
        trans_empty.matrix_world.translation, centre)
    # Its location F-curves shifted uniformly by the rebase delta
    # (0, -0.5, 0.5): x keeps the keyed motion (0 -> 2) unshifted,
    # y/z carry the rebase offset (-0.5 / +0.5).
    action = trans_empty.animation_data.action
    curves = {(c.data_path, c.array_index):
              [round(k.co[1], 5) for k in c.keyframe_points]
              for c in action.fcurves if c.data_path == "location"}
    assert curves[("location", 0)] == [0.0, 0.0, 2.0], curves
    assert curves[("location", 1)] == [-0.5, -0.5, -0.5], curves
    assert curves[("location", 2)] == [0.5, 0.5, 0.5], curves
    # No other channel was created or touched: the action holds exactly
    # the three location curves (the dataref curve only exists in
    # export-compatibility mode, and the rebase helper only ever
    # iterates location curves).
    assert {c.data_path for c in action.fcurves} == {"location"}, (
        [c.data_path for c in action.fcurves])
    # The rotation Empty's pivot is untouched (never rebased): its local
    # transform is exactly the folded static placement.
    rot_empty = next(e for e in scene.objects if e.get("xplane_animated")
                     and e["xplane_node_kind"] == "keyed_rot")
    assert tuple(round(v, 5) for v in rot_empty.matrix_local.translation) == (0.0, -5.0, 0.0)
    # Posed geometry unchanged at every frame (the rebase preserves
    # world geometry exactly; the root stays at the datum).
    scene.frame_set(0)
    assert_same_points(world_corner_points(), rest_pts)
    scene.frame_set(1)
    assert_same_points(world_corner_points(), min_pts)
    scene.frame_set(100)
    assert_same_points(world_corner_points(), max_pts)


def test_rig_root_empty_stays_at_obj_datum():
    # DESIGN-0.9 §2.2 REVERTED before delivery: the per-file root Empty
    # stays at the OBJ datum (0,0,0) — it is the file anchor.  Moving it
    # to the mesh centroid displaced every file's content in the scene
    # by its own centroid (SF-50 gear: 2.8 m), and compensating the
    # children instead would shift the export, because the exporter
    # bakes relative to the root.  The root at the datum is the only
    # place where the scene and the export agree.  The real-model
    # scene-assembly check is tests/test_scene_assembly.py.
    path = write("anim/root_datum.obj", animated_source())
    obj = run_operator(path, import_animations=True)
    assert obj.type == "EMPTY"
    assert tuple(obj.location) == (0.0, 0.0, 0.0), obj.location
    assert tuple(obj.matrix_world.translation) == (0.0, 0.0, 0.0)
    assert "xplane_root_centroid" not in obj
    # A mesh root is at the datum too, and so is a mesh-less
    # (lights-only) root.
    flat = run_operator(write("anim/root_flat.obj", quad_source()),
                        import_animations=True)
    assert flat.type == "MESH"
    assert tuple(flat.location) == (0.0, 0.0, 0.0)
    assert "xplane_root_centroid" not in flat
    text = HEADER + "LIGHT_PARAM airplane_nav_left_size -5.39 0.78 0.85 0.50 -0.40\n"
    lights_only = run_operator(write("anim/root_lights.obj", text),
                               import_animations=True)
    assert lights_only.type == "EMPTY"
    assert tuple(lights_only.location) == (0.0, 0.0, 0.0)
    assert "xplane_root_centroid" not in lights_only


def test_rig_light_under_keyed_carrier_with_static_offset():
    # 0.9.0 (DESIGN-0.9 §2.5.1): the Cessna tail-light bug — a light
    # under a keyed rotation block with a static placement (ANIM_trans
    # T1, keyed rotation, inverse ANIM_trans -T1) was placed with the
    # fold-only matrix (identity for the carrier), landing ~6 m behind
    # the tail.  It must sit at its effective rest position, parented
    # under the carrier with the carrier-relative local location.
    from xplane_obj_importer.parser import parse_xplane_obj
    text = HEADER
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\n"
    text += (
        "ANIM_begin\n"
        "ANIM_trans 1 2 3\n"
        "ANIM_rotate 0 0 1 15 -15 -20 20 sim/test/rudder\n"
        "ANIM_trans -1 -2 -3\n"
        "LIGHT_PARAM airplane_nav_tail_size 4 5 6 0.50 0.40\n"
        "TRIS 0 3\n"
        "ANIM_end\n"
    )
    path = write("anim/rudder_light.obj", text)
    obj = run_operator(path, import_animations=True)
    scene = bpy.context.scene
    light = next(o for o in scene.objects if o.type == "LIGHT")
    carrier = next(o for o in scene.objects if o.get("xplane_animated"))
    assert light.parent is carrier
    # Rest: the effective position is p itself (T1.R(0).T2.p = p); XP
    # (4,5,6) -> Blender (4,-6,5).  The carrier sits at T1 -> Blender
    # (1,-3,2), so the local location is (3,-3,3).
    scene.frame_set(0)
    bpy.context.view_layer.update()
    root_shift = Vector(obj.location)
    assert tuple(round(c, 4) for c in (light.matrix_world.translation - root_shift)) == (4.0, -6.0, 5.0)
    assert tuple(round(c, 4) for c in light.location) == (3.0, -3.0, 3.0)
    assert json.loads(obj["xplane_animation_warnings"]) == []
    # Posed: at dataref 20 (frame 100, -15 deg) the light must match the
    # parser's effective position, not swing on a 6 m arc.
    parsed = parse_xplane_obj(path, animation_value=20.0)
    expected = Vector(parsed.lights[0].world_position_blender)
    scene.frame_set(100)
    bpy.context.view_layer.update()
    got = light.matrix_world.translation - root_shift
    assert (got - expected).length < 1e-4, (got, expected)


def test_rig_emitter_under_keyed_carrier_with_static_offset():
    # 0.9.0: the same latent bug as the lights (DESIGN-0.9 §2.5.1), same
    # fix, for particle emitter markers.
    text = HEADER
    text += "POINT_COUNTS 0 0 0 0\nPARTICLE_SYSTEM test.pss\n"
    text += (
        "ANIM_begin\n"
        "ANIM_trans 1 2 3\n"
        "ANIM_rotate 0 0 1 15 -15 -20 20 sim/test/rudder\n"
        "ANIM_trans -1 -2 -3\n"
        "EMITTER test_effect 4 5 6 0 0 0 0\n"
        "ANIM_end\n"
    )
    path = write("anim/rudder_emitter.obj", text)
    obj = run_operator(path, import_animations=True)
    scene = bpy.context.scene
    marker = next(o for o in scene.objects if o.get("xplane_emitter_name"))
    carrier = next(o for o in scene.objects if o.get("xplane_animated"))
    assert marker.parent is carrier
    # No meshes: the root stays at the datum, so world == effective.
    assert tuple(obj.location) == (0.0, 0.0, 0.0)
    scene.frame_set(0)
    bpy.context.view_layer.update()
    assert tuple(round(c, 4) for c in marker.matrix_world.translation) == (4.0, -6.0, 5.0)
    assert tuple(round(c, 4) for c in marker.location) == (3.0, -3.0, 3.0)


def test_rig_light_named_param_def_warns():
    # 0.9.0 (DESIGN-0.9 §2.5.3): a LIGHT_NAMED whose name has a
    # LIGHT_PARAM_DEF cancels the whole XPlane2Blender export in the
    # real UI — the import must warn loudly.  The defs come from
    # XPlane2Blender's lights.txt, which is not loaded in this suite,
    # so the loader is stubbed here (the roundtrip test covers the real
    # lights.txt state).
    import xplane_obj_importer.blender_import as bi
    real_loader = bi._load_light_param_defs
    bi._load_light_param_defs = lambda: {"airplane_nav_left_size": ["SIZE", "DIR_MAG"]}
    try:
        text = HEADER
        text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\nTRIS 0 3\n"
        text += "LIGHT_NAMED airplane_nav_left_size 1 2 3\n"
        path = write("anim/named_paramdef.obj", text)
        obj = run_operator(path, import_animations=True)
    finally:
        bi._load_light_param_defs = real_loader
    warnings = json.loads(obj["xplane_animation_warnings"])
    assert any("LIGHT_NAMED 'airplane_nav_left_size'" in w and "cancels" in w
               for w in warnings), warnings
    # The light is still imported (warn, don't drop).
    assert obj["xplane_lights"] == 1


def test_rig_light_spill_custom_alpha_warns():
    # 0.9.0 (DESIGN-0.9 §2.5.4): a spill alpha != 1 never roundtrips
    # (Blender colour is RGB-only) — warn at import.
    # 0.14.2 (P14): superseded — with the spill-alpha hook live the
    # original R G B A tokens are kept for the re-export, so the alpha
    # roundtrips exactly and there is nothing to warn about; the
    # warning fires ONLY without the hook (0.14.1 fallback: folded
    # RGB, alpha 1).  Same two-branch shape as
    # test_011_spill_custom_alpha_folded.
    text = HEADER
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\nTRIS 0 3\n"
    text += "LIGHT_SPILL_CUSTOM -1 0.5 2 0 1 0 0.8 0.5 0 0 -1 0.9 sim/test/spill_dref\n"
    path = write("anim/spill_alpha.obj", text)
    obj = run_operator(path, import_animations=True)
    warnings = json.loads(obj["xplane_animation_warnings"])
    lights = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    assert len(lights) == 1
    light = lights[0]
    if light.get("xplane_light_spill_alpha_exact"):
        assert light["xplane_light_spill_rgba"] == "0 1 0 0.8"
        assert not any("writes alpha 1" in w for w in warnings), warnings
    else:
        assert any("LIGHT_SPILL_CUSTOM" in w and "alpha 0.8" in w
                   for w in warnings), warnings


def test_rig_collapse_preserves_meshless_keyed_trans():
    # 0.9.0 (DESIGN-0.9 §2.3): a keyed_trans Empty with no descendant
    # mesh is a real animation channel, not clutter — it must survive
    # the import (the B738 has 118 of them).
    text = HEADER
    text += "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\nTRIS 0 3\n"
    text += (
        "ANIM_begin\n"
        "ANIM_trans_begin sim/test/marker\n"
        "ANIM_trans_key 0 0 0 0\n"
        "ANIM_trans_key 1 0.001 0 0\n"
        "ANIM_trans_end\n"
        "ANIM_end\n"
    )
    path = write("anim/meshless_trans.obj", text)
    obj = run_operator(path, import_animations=True)
    assert obj["xplane_animated_nodes"] == 1
    assert obj["xplane_collapsed_wrappers"] == 0
    keyed = [o for o in bpy.context.scene.objects if o.get("xplane_animated")]
    assert len(keyed) == 1 and keyed[0]["xplane_dataref"] == "sim/test/marker"


def test_collapse_static_wrapper_helper():
    # The collapse helper itself, on a hand-built scene (the importer
    # never creates a static wrapper, so no real file exercises it):
    # a static wrapper Empty with one static child Empty collapses,
    # the child's world transform is preserved.
    from xplane_obj_importer.blender_import import _collapse_static_wrappers
    clear_scene()
    parent = bpy.data.objects.new("parent", None)
    bpy.context.scene.collection.objects.link(parent)
    wrapper = bpy.data.objects.new("wrapper", None)
    bpy.context.scene.collection.objects.link(wrapper)
    wrapper.parent = parent
    wrapper.location = (1.0, 0.0, 0.0)
    child = bpy.data.objects.new("child", None)
    bpy.context.scene.collection.objects.link(child)
    child.parent = wrapper
    child.location = (0.0, 2.0, 0.0)
    node_objects = {1: wrapper, 2: child}
    collapsed = _collapse_static_wrappers(node_objects, parent)
    assert collapsed == ["wrapper"], collapsed
    assert child.parent is parent
    assert tuple(round(c, 5) for c in child.matrix_world.translation) == (1.0, 2.0, 0.0)
    assert 1 not in node_objects and 2 in node_objects
    assert "wrapper" not in bpy.data.objects


def _hidden_warning_source():
    # 4 visible triangles + 150 hidden ones (same triangle repeated;
    # the weld merges vertices, not triangles, so the counts hold).
    text = HEADER
    for base in range(4):
        x = base * 2
        text += (f"VT {x} 0 0 1 0 0 0 0\nVT {x} 0 1 1 0 0 1 0\n"
                 f"VT {x} 1 0 1 0 0 0 1\n")
    text += "IDX10 0 1 2 3 4 5 6 7 8 9 10 11\nTRIS 0 12\n"
    text += "ATTR_draw_disable\n"
    for i in range(150):
        text += "VT 10 0 0 1 0 0 0 0\nVT 10 0 1 1 0 0 1 0\nVT 10 1 0 1 0 0 0 1\n"
    text += "IDX10 " + " ".join(str(i) for i in range(12, 12 + 150 * 3)) + "\n"
    text += f"TRIS 12 {150 * 3}\n"
    text += "ATTR_draw_enable\n"
    return text


def test_hidden_triangle_warning_in_report():
    # 0.9.0 (DESIGN-0.9 §2.6): few visible + many hidden triangles
    # (plain C172 cockpit: 4 visible + 6,556 hidden) must warn loudly
    # in the import report, in single-OBJ and in .acf mode.
    import contextlib
    import io
    from xplane_obj_importer.parser import parse_xplane_obj
    path = write("anim/few_visible.obj", _hidden_warning_source())
    parsed = parse_xplane_obj(path)
    assert parsed.emitted_triangles == 4, parsed.emitted_triangles
    assert parsed.skipped_hidden_triangles == 150, parsed.skipped_hidden_triangles
    clear_scene()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = bpy.ops.import_scene.xplane_obj(
            filepath=path, automatic_identification=False)
    assert result == {"FINISHED"}, result
    out = buf.getvalue()
    assert "only 4 visible triangles" in out, out
    assert "Include Hidden Geometry" in out, out
    # .acf mode: the same warning lands in the aircraft report.
    base = os.path.join(TMP, "synth_hidden")
    os.makedirs(os.path.join(base, "objects"), exist_ok=True)
    with open(os.path.join(base, "objects", "h.obj"), "w") as handle:
        handle.write(_hidden_warning_source())
    acf = ("A\n1100\nACF\n\nP _obja/count 1\n"
           "P _obja/0/_v10_att_file_stl objects/h.obj\n"
           "P _obja/0/_obj_flags 64\n")
    acf_path = os.path.join(base, "synth_hidden.acf")
    with open(acf_path, "w") as handle:
        handle.write(acf)
    clear_scene()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = bpy.ops.import_scene.xplane_acf(
            filepath=acf_path, automatic_identification=True)
    assert result == {"FINISHED"}, result
    out = buf.getvalue()
    assert "few visible triangles, many hidden" in out, out
    assert "h.obj" in out and "Include Hidden Geometry" in out, out


# ---------------------------------------------------------------------------
# 0.11.0 tests (A1/A3/A5/A6/A7/A8/A9/A10/A11/A12/A13, B5)
# ---------------------------------------------------------------------------

_XP2B_REGISTERED = False


def _ensure_xp2b():
    """Register XPlane2Blender 4.5.0 from the VM source copy and load its
    lights.txt (the state the real Blender UI runs in).  Returns False
    when the source is absent, so XP2B-dependent tests can skip."""
    global _XP2B_REGISTERED
    if _XP2B_REGISTERED:
        return True
    xp2b_dir = os.environ.get("XP2B_DIR", "/home/hatch/workspace/xplane-0.7/xp2b")
    if not os.path.isdir(xp2b_dir):
        return False
    if xp2b_dir not in sys.path:
        sys.path.insert(0, xp2b_dir)
    import io_xplane2blender as xp
    xp.register()
    try:
        from io_xplane2blender.xplane_utils.xplane_lights_txt_parser import (
            parse_lights_file)
        parse_lights_file()
    except Exception:
        pass
    _XP2B_REGISTERED = True
    return True


def _tri_text():
    return ("VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\n"
            "VT 0 1 0 1 0 0 0 1\nIDX10 0 1 2\n")


def test_011_light_level_reset_verified():
    # T1 (A1, verify + test only): a light level, then
    # ATTR_light_level_reset, then a plain batch — the reset batch must
    # carry NO light level (index -1, XP2B lightLevel off), while the
    # level batches keep theirs.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    text = HEADER + _tri_text()
    text += ("ATTR_light_level 0 1 sim/test/level_a\nTRIS 0 3\n"
             "ATTR_light_level 0 0.5 sim/test/level_b 800\nTRIS 0 3\n"
             "ATTR_light_level_reset\nTRIS 0 3\n")
    path = write("011/levels.obj", text)
    obj = run_operator(path, import_animations=True)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert len(meshes) == 3, [o.name for o in meshes]
    by_index = {int(o["xplane_light_level_index"]): o for o in meshes}
    assert sorted(by_index) == [-1, 0, 1], sorted(by_index)
    for index in (0, 1):
        mesh = by_index[index]
        assert mesh["xplane_light_level"] is True
        assert mesh.xplane.lightLevel is True
    reset_mesh = by_index[-1]
    assert reset_mesh.get("xplane_light_level") is not True
    assert reset_mesh.xplane.lightLevel is False
    assert obj["xplane_light_levels"] == 2
    # T1: the XP2B export is correct for the reset batch — 0 errors,
    # both level lines present, and the reset batch's triangles carry
    # NO level.  Correction to DESIGN-0.11 T1 ("exactly 1
    # ATTR_light_level_reset"): XP2B only writes the reset on a
    # set->unset transition (its resetter), and the rig bucket sort
    # puts light_index -1 first, so the unset batch is exported before
    # any level batch and no reset is needed or written.  The reset
    # batch is the first TRIS in the export, before the first level
    # line — that IS the reset, by position.
    from io_xplane2blender.xplane_types import xplane_file
    output = xplane_file.createFileFromBlenderRootObject(
        obj, bpy.context.view_layer).write()
    assert not xplane_file.logger.findErrors()
    assert output.count("ATTR_light_level_reset") == 0, output
    assert "ATTR_light_level\t0\t1\tsim/test/level_a" in output
    assert "ATTR_light_level\t0\t0.5\tsim/test/level_b\t800" in output
    assert output.index("TRIS") < output.index("ATTR_light_level"), output


def test_011_poly_os_reset_attribute():
    # A3: a poly_os batch plus a poly_os-0 batch — the poly_os-0 mesh's
    # slot-0 material must carry a custom ATTR_poly_os "0" (weight
    # 1000), so the re-export resets the offset for later batches.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    text = HEADER + _tri_text()
    text += "ATTR_poly_os 2\nTRIS 0 3\nATTR_poly_os 0\nTRIS 0 3\n"
    path = write("011/poly_os.obj", text)
    obj = run_operator(path, import_animations=True)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert len(meshes) == 2, [o.name for o in meshes]
    found_reset = False
    for mesh in meshes:
        mat = mesh.data.materials[0]
        attrs = {a.name: a for a in mat.xplane.customAttributes}
        if "ATTR_poly_os" in attrs:
            found_reset = True
            assert attrs["ATTR_poly_os"].value == "0"
            assert attrs["ATTR_poly_os"].weight == 1000
    assert found_reset, "no ATTR_poly_os reset attribute on any material"


def test_011_draped_scenery_layer():
    # A5: a draped file exports as scenery, not aircraft (XP2B fails
    # draped under aircraft/cockpit validation).
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    text = HEADER + _tri_text() + "ATTR_draped\nTRIS 0 3\n"
    path = write("011/draped.obj", text)
    obj = run_operator(path, import_animations=True)
    assert obj.xplane.layer.export_type == "scenery"
    assert obj["xplane_export_type"] == "scenery"


def test_011_layer_group_and_tilted():
    # A6/A7: header state lands on the XP2B layer.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    text = (HEADER + _tri_text()
            + "ATTR_layer_group terrain -2\nTILTED\nTRIS 0 3\n")
    path = write("011/layer_group.obj", text)
    obj = run_operator(path, import_animations=True)
    layer = obj.xplane.layer
    assert layer.layer_group == "terrain"
    assert layer.layer_group_offset == -2
    assert layer.tilted is True


def test_011_cockpit_region():
    # A8: COCKPIT_REGION 100 200 300 400 — XP2B's `top` is really the
    # bottom, width/height are floor(log2(pixel size)).
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    text = (HEADER + _tri_text()
            + "ATTR_cockpit\nCOCKPIT_REGION 100 200 300 400\nTRIS 0 3\n")
    path = write("011/region.obj", text)
    obj = run_operator(path, import_animations=True)
    layer = obj.xplane.layer
    assert layer.cockpit_regions == "1", layer.cockpit_regions
    region = layer.cockpit_region[0]
    assert region.left == 100 and region.top == 200
    assert region.width == 7 and region.height == 7  # floor(log2(200))


def test_011_shade_flat_smooth_faces():
    # A11: per-face use_smooth follows the material's ATTR_shade_*.
    text = HEADER + _tri_text()
    text += "ATTR_shade_flat\nTRIS 0 3\nATTR_shade_smooth\nTRIS 0 3\n"
    path = write("011/shade.obj", text)
    obj = run_operator(path)  # static: one mesh, two materials
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert len(meshes) == 1, [o.name for o in meshes]
    mesh = meshes[0].data
    assert len(mesh.materials) == 2
    for poly in mesh.polygons:
        # Slot 0 is the flat batch, slot 1 the smooth batch.
        assert poly.use_smooth == (poly.material_index == 1), (
            poly.material_index, poly.use_smooth)


def test_011_solid_camera_buckets_split():
    # A9: two otherwise-identical batches differing only in
    # ATTR_solid_camera become two mesh objects (mixed buckets split).
    text = HEADER + _tri_text()
    text += "TRIS 0 3\nATTR_solid_camera\nTRIS 0 3\n"
    path = write("011/solidcam.obj", text)
    obj = run_operator(path, import_animations=True)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert len(meshes) == 2, [o.name for o in meshes]
    assert any("_solidcam" in o.name for o in meshes), [o.name for o in meshes]
    assert any("_solidcam" not in o.name for o in meshes)


def test_011_spill_custom_alpha_folded():
    # A10: LIGHT_SPILL_CUSTOM alpha 0.5 folds into the RGB (additive
    # lights), the original alpha stays as an inspection property.
    # 0.14.2 (P14): when the spill-alpha hook is live (XPlane2Blender
    # registered — the suite registers 4.5.0 before this test) the
    # original R G B A tokens are kept for the re-export and the
    # "re-export writes alpha 1" warning must NOT fire, because it is
    # no longer true; without the hook (no XP2B) the 0.14.1 fallback
    # applies and the warning fires instead.
    text = HEADER + _tri_text() + "TRIS 0 3\n"
    text += ("LIGHT_SPILL_CUSTOM 0 0 0 1 0.5 0 0.5 2 0 0 -1 0.9 "
             "sim/test/spill_dref\n")
    path = write("011/spill.obj", text)
    obj = run_operator(path, import_animations=True)
    lights = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    assert len(lights) == 1
    light = lights[0]
    assert tuple(round(c, 5) for c in light.data.color) == (0.5, 0.25, 0.0)
    assert light["xplane_light_spill_alpha"] == 0.5
    warnings = json.loads(obj["xplane_animation_warnings"])
    if light.get("xplane_light_spill_alpha_exact"):
        assert light["xplane_light_spill_rgba"] == "1 0.5 0 0.5"
        assert not any("writes alpha 1" in w for w in warnings), warnings
    else:
        assert any("alpha 0.5 folded" in w for w in warnings), warnings


def test_011_custom_light_alpha_folded():
    # A10: LIGHT_CUSTOM token 3 is alpha, not energy — it folds into
    # the RGB and Blender energy stays at its default.
    text = HEADER + _tri_text() + "TRIS 0 3\n"
    text += "LIGHT_CUSTOM 0 0 0 1 0.5 0 0.5 2 0 0 1 1 sim/test/custom_dref\n"
    path = write("011/custom.obj", text)
    obj = run_operator(path, import_animations=True)
    lights = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    assert len(lights) == 1
    light = lights[0]
    assert tuple(round(c, 5) for c in light.data.color) == (0.5, 0.25, 0.0)
    assert light["xplane_light_custom_alpha"] == 0.5
    # Default Blender point-light energy (not the 0.5 alpha).
    default = bpy.data.lights.new("probe", "POINT").energy
    assert light.data.energy == default


def test_011_named_light_aim():
    # A13: a directional LIGHT_NAMED aims along the fixed DXYZ from
    # XP2B's lights.txt (taillight: DX 0.5, DY 0.86, DZ -0.4), so the
    # re-export does not gain an autocorrect ANIM_rotate.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    from xplane_obj_importer.blender_import import _named_light_direction
    aim = _named_light_direction("taillight")
    assert aim is not None, "taillight has no fixed direction in lights.txt"
    text = HEADER + _tri_text() + "TRIS 0 3\nLIGHT_NAMED taillight 1 2 3\n"
    path = write("011/named_aim.obj", text)
    obj = run_operator(path, import_animations=True)
    lights = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    assert len(lights) == 1
    light = lights[0]
    assert light.rotation_mode == "QUATERNION"
    from mathutils import Vector as _V
    from xplane_obj_importer.parser import xp_to_blender_vec
    direction_b = _V(xp_to_blender_vec(*aim)).normalized()
    expected = _V((0.0, 0.0, -1.0)).rotation_difference(direction_b)
    got = light.rotation_quaternion
    assert all(abs(a - b) < 1e-5 for a, b in zip(got, expected)), (got, expected)


def test_011_param_light_aim_frame1():
    # A13: a param light under a keyed carrier is aimed at the
    # carrier's FRAME-1 pose (what XP2B evaluates), not its rest pose.
    import xplane_obj_importer.blender_import as bi
    real_loader = bi._load_light_param_defs
    # Def columns: DX/DY/DZ are params 5/6/7 of the light's params.
    bi._load_light_param_defs = lambda: {
        "airplane_test_dir": ["SIZE", "WIDTH", "INDEX", "INTENSITY",
                              "ZERO", "DX", "DY", "DZ"]}
    try:
        text = HEADER + _tri_text()
        text += (
            "ANIM_begin\n"
            "ANIM_rotate_begin 0 0 1 sim/test/rudder\n"
            "ANIM_rotate_key 0 0\n"
            "ANIM_rotate_key 1 90\n"
            "ANIM_rotate_end\n"
            "LIGHT_PARAM airplane_test_dir 1 0.5 0 1 0.5 0 1 0 0 0 1\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        path = write("011/param_frame1.obj", text)
        obj = run_operator(path, import_animations=True)
    finally:
        bi._load_light_param_defs = real_loader
    lights = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    assert len(lights) == 1
    light = lights[0]
    # Frame 1 holds dataref 0 in this file (keys 0->0, 1->90), so
    # the carrier is at 0 deg at frame 1 and the frame-1 pass must
    # leave the light aimed along its XP direction in world space.
    # (The pass matters when the carrier's frame-1 pose differs from
    # its rest pose; this file pins the mechanism end to end.)
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    from mathutils import Vector as _V
    from xplane_obj_importer.parser import xp_to_blender_vec
    direction_b = _V(xp_to_blender_vec(0.0, 0.0, 1.0)).normalized()
    expected = _V((0.0, 0.0, -1.0)).rotation_difference(direction_b)
    world_quat = (light.matrix_world.to_quaternion()
                  if light.parent is None else
                  light.parent.matrix_world.to_quaternion() @ light.rotation_quaternion)
    assert all(abs(a - b) < 1e-5 for a, b in zip(world_quat, expected)), (
        world_quat, expected)
    bpy.context.scene.frame_set(0)


def test_011_static_rotate_light_folds_orientation():
    # A13: a light under a rotation-only static chain (no triangles in
    # the chain, exactly one light) gets the chain rotation folded into
    # its own quaternion — no static ANIM_rotate Empty is created.
    text = HEADER + _tri_text()
    text += (
        "ANIM_begin\n"
        "ANIM_rotate 0 0 1 90\n"
        "ANIM_begin\n"
        "ANIM_trans 1 0 0 1 0 0 0 0 none\n"
        "TRIS 0 3\n"
        "ANIM_end\n"
        "LIGHT_PARAM airplane_nav_left_size 0 0 0 0.5 0.4\n"
        "ANIM_end\n"
    )
    path = write("011/static_rotate_light.obj", text)
    obj = run_operator(path, import_animations=True)
    lights = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    assert len(lights) == 1
    light = lights[0]
    assert light.parent is obj, "light must sit under the rig root, not a rotate Empty"
    assert light.rotation_mode == "QUATERNION"
    # The folded orientation is the parser's static_orientation
    # (90 deg about Z in X-Plane space, converted to Blender space).
    from mathutils import Matrix as _M
    from xplane_obj_importer.parser import parse_xplane_obj
    parsed = parse_xplane_obj(path, collect_animations=True)
    expected = parsed.lights[0].static_orientation
    assert expected is not None
    expected_quat = _M((tuple(expected[0:4]), tuple(expected[4:8]),
                        tuple(expected[8:12]), tuple(expected[12:16]))
                       ).to_quaternion()
    assert all(abs(a - b) < 1e-5
               for a, b in zip(light.rotation_quaternion, expected_quat)), (
        light.rotation_quaternion, expected_quat)


def _real_model_011(rel):
    if os.environ.get("XP11_AIRCRAFT"):
        path = os.path.join(os.environ["XP11_AIRCRAFT"], rel.replace("Boeing-B747-400/", "Boeing B747-400/"))
        if os.path.isfile(path):
            return path
    for base in ("/home/hatch/workspace/xplane-0.8.1/aircraft",
                 "/home/hatch/workspace/xplane-0.10/aircraft"):
        path = os.path.join(base, rel)
        if os.path.isfile(path):
            return path
    return None


def test_011_hidden_retry_plain_cockpit():
    # T14 (A12): the plain C172SP cockpit (4 visible + 6,556 skipped
    # hidden) re-imports with hidden geometry: 6,560 triangles, and
    # the retry is reported.
    from xplane_obj_importer.blender_import import import_file
    path = _real_model_011("Cessna 172SP/Cessna_172SP_cockpit.obj")
    if path is None:
        raise SkipTest("Cessna_172SP_cockpit.obj not found")
    clear_scene()
    result = import_file(bpy.context, path)
    assert result.hidden_retried is True
    assert result.parsed.emitted_triangles == 6560, (
        result.parsed.emitted_triangles)
    assert "few visible, many hidden" in result.hidden_retry_message


def test_011_hidden_no_retry_legit_cockpits():
    # T15 (A12): the B738/B747/MD-80 plain cockpits have hundreds of
    # visible triangles — no retry, no second parse.
    from xplane_obj_importer.blender_import import import_file
    for rel in ("Boeing B737-800/b738_cockpit.obj",
                "Boeing-B747-400/747-400_cockpit.obj",
                "McDonnell Douglas MD-80/MD80_cockpit.obj"):
        path = _real_model_011(rel)
        if path is None:
            raise SkipTest(f"{rel} not found")
        clear_scene()
        result = import_file(bpy.context, path)
        visible = (result.parsed.emitted_triangles
                   - result.parsed.emitted_hidden_triangles)
        assert result.hidden_retried is False, rel
        assert visible > 100, (rel, visible)


def test_011_package_particles():
    # B5: after a (fake) re-export, the operator copies the .pss and
    # its TEXTURE-named .png next to the exported OBJ, byte-identical;
    # a missing source warns and never fails.
    from xplane_obj_importer.blender_import import import_file
    clear_scene()
    # Source .pss + texture in a "source" dir.
    src_dir = os.path.join(TMP, "011", "src")
    os.makedirs(src_dir, exist_ok=True)
    pss_path = os.path.join(src_dir, "test_particles.pss")
    tex_path = os.path.join(src_dir, "particle_tex.png")
    with open(pss_path, "wb") as handle:
        handle.write(b"PSS fake\nTEXTURE particle_tex.png\n")
    with open(tex_path, "wb") as handle:
        handle.write(b"PNG fake bytes")
    # A root object carrying the importer's stored source path.
    root = bpy.data.objects.new("particles_root", None)
    bpy.context.scene.collection.objects.link(root)
    root["xplane_particle_system_source"] = pss_path
    bpy.context.view_layer.objects.active = root
    # Fake exported OBJ (what XP2B would write) in another dir.
    exp_dir = os.path.join(TMP, "011", "export")
    os.makedirs(exp_dir, exist_ok=True)
    exported = os.path.join(exp_dir, "particles.obj")
    with open(exported, "w") as handle:
        handle.write("I\n800\nOBJ\nPARTICLE_SYSTEM test_particles.pss\n")
    result = bpy.ops.import_scene.xplane_package_particles(filepath=exported)
    assert result == {"FINISHED"}, result
    copied_pss = os.path.join(exp_dir, "test_particles.pss")
    copied_tex = os.path.join(exp_dir, "particle_tex.png")
    assert os.path.isfile(copied_pss) and os.path.isfile(copied_tex)
    with open(copied_pss, "rb") as handle:
        assert handle.read() == b"PSS fake\nTEXTURE particle_tex.png\n"
    with open(copied_tex, "rb") as handle:
        assert handle.read() == b"PNG fake bytes"
    # Missing source: warns, still finishes, copies nothing.
    root["xplane_particle_system_source"] = os.path.join(
        src_dir, "no_such.pss")
    exp2 = os.path.join(exp_dir, "particles2.obj")
    with open(exp2, "w") as handle:
        handle.write("I\n800\nOBJ\nPARTICLE_SYSTEM no_such.pss\n")
    result = bpy.ops.import_scene.xplane_package_particles(filepath=exp2)
    assert result == {"FINISHED"}, result
    assert not os.path.isfile(os.path.join(exp_dir, "no_such.pss"))


# ---------------------------------------------------------------------------
# 0.12.0 tests (DESIGN-0.12 §13.2)
# ---------------------------------------------------------------------------

def _synthetic(name):
    return os.path.join(ROOT, "test", "synthetic", name)


def test_012_lod_layer_props_and_vectors():
    # B1: the layer holds the LOD table; every mesh/light/empty holds
    # its own single-True bucket vector.  The all-False trap regression:
    # NO object with override_lods True may have an all-False vector
    # (XP2B writes such an object in NO bucket).
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    root = run_operator(_synthetic("lod_selective.obj"),
                        import_animations=True)
    layer = root.xplane.layer
    assert layer.lods == "3", layer.lods
    assert (layer.lod[0].near, layer.lod[0].far) == (0, 100)
    assert (layer.lod[1].near, layer.lod[1].far) == (100, 500)
    assert (layer.lod[2].near, layer.lod[2].far) == (500, 5000)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    assert len(meshes) == 3, [o.name for o in meshes]
    for obj in meshes:
        assert obj.xplane.override_lods is True, obj.name
        vec = list(obj.xplane.lod)
        assert sum(vec) == 1, (obj.name, vec)
    # The three buckets are all represented, exactly once each.
    buckets = sorted(tuple(i for i, v in enumerate(o.xplane.lod) if v)
                     for o in meshes)
    assert buckets == [(0,), (1,), (2,)], buckets
    # Every object in the scene with override_lods on has a non-empty
    # vector (meshes, lights, empties — the trap regression).
    for obj in bpy.data.objects:
        try:
            xp = obj.xplane
        except Exception:
            continue
        if getattr(xp, "override_lods", False):
            assert any(xp.lod), (obj.name, list(xp.lod))


def test_012_lod_dedupe_lights():
    # B1: the identical LIGHT_PARAM in LOD 0 and LOD 1 collapses to ONE
    # light object whose vector is the union {0, 1}.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    run_operator(_synthetic("lod_selective.obj"),
                 import_animations=True)
    lights = [o for o in bpy.data.objects if o.type == "LIGHT"]
    assert len(lights) == 2, [o.name for o in lights]
    landing = [o for o in lights if "landing" in o.name]
    assert len(landing) == 1, [o.name for o in lights]
    assert list(landing[0].xplane.lod) == [True, True, False, False], (
        list(landing[0].xplane.lod))
    assert landing[0].xplane.override_lods is True


def test_012_line_mesh_markers():
    # B2: one edge-only line mesh per LINES command, with the marker,
    # the 9000+ weight band and the colour attribute.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    run_operator(_synthetic("lines.obj"),
                 import_animations=True)
    line_meshes = [o for o in bpy.data.objects
                   if o.type == "MESH" and o.get("xplane_line_mesh")]
    assert len(line_meshes) == 1, [o.name for o in bpy.data.objects]
    obj = line_meshes[0]
    assert len(obj.data.polygons) == 0, "line mesh must have no faces"
    assert len(obj.data.edges) == 2, len(obj.data.edges)
    assert len(obj.data.vertices) == 4, len(obj.data.vertices)
    assert obj.xplane.override_weight is True
    assert obj.xplane.weight == 9000, obj.xplane.weight
    attr = obj.data.color_attributes.get("xplane_line_color")
    assert attr is not None
    colors = [tuple(c.color)[:3] for c in attr.data]
    assert colors == [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                      (0.0, 0.0, 1.0), (1.0, 1.0, 0.0)], colors


def test_012_wheel_empties():
    # B3: two wheel Empties (CIRCLE, special_type wheel, gear/wheel
    # indices, euler = (theta, psi, -phi) from the line's angles).
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    run_operator(_synthetic("landing_gear.obj"),
                 import_animations=True)
    wheels = [o for o in bpy.data.objects
              if o.get("xplane_landing_gear")]
    assert len(wheels) == 2, [o.name for o in bpy.data.objects]
    by_name = {o.name: o for o in wheels}
    assert "gear0_wheel0" in by_name and "gear1_wheel2" in by_name, by_name
    for obj in wheels:
        assert obj.empty_display_type == "CIRCLE", obj.name
        props = obj.xplane.special_empty_props
        assert props.special_type == "wheel", props.special_type
    w0 = by_name["gear0_wheel0"]
    assert (w0.xplane.special_empty_props.wheel_props.gear_index,
            w0.xplane.special_empty_props.wheel_props.wheel_index) == (0, 0)
    w1 = by_name["gear1_wheel2"]
    assert (w1.xplane.special_empty_props.wheel_props.gear_index,
            w1.xplane.special_empty_props.wheel_props.wheel_index) == (1, 2)
    # The second gear's angles (phi 10, theta 20, psi 30) roundtrip
    # through euler = (theta, psi, -phi).
    assert abs(math.degrees(w1.rotation_euler[0]) - 20.0) < 1e-6
    assert abs(math.degrees(w1.rotation_euler[1]) - 30.0) < 1e-6
    assert abs(math.degrees(w1.rotation_euler[2]) - -10.0) < 1e-6


def test_012_decal_layer_props():
    # B4: the two DECAL_LIB lines land on the layer props; the source
    # paths are kept on the root for the packaging operator.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    root = run_operator(_synthetic("decal.obj"))
    layer = root.xplane.layer
    assert layer.file_decal1 == "test1.dcl", layer.file_decal1
    assert layer.file_decal2 == "test2.dcl", layer.file_decal2
    assert root.get("xplane_decal_lib_source") == "test1.dcl"
    assert root.get("xplane_decal_lib_source_2") == "test2.dcl"


def test_012_rain_layer_props():
    # C2: RAIN_scale (< 1.0), the two THERMAL_source2 slots and the two
    # wipers land on the layer rain props.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    root = run_operator(_synthetic("rain.obj"))
    rain = root.xplane.layer.rain
    assert abs(rain.rain_scale - 0.5) < 1e-6, rain.rain_scale
    assert rain.thermal_texture == "thermal.png", rain.thermal_texture
    assert rain.thermal_source_1_enabled is True
    assert rain.thermal_source_1.defrost_time == "sim/test/heat1"
    assert rain.thermal_source_1.dataref_on_off == "sim/test/onoff1"
    assert rain.thermal_source_2_enabled is True
    assert rain.thermal_source_2.defrost_time == "sim/test/heat2"
    assert rain.wiper_texture == "wiper.png", rain.wiper_texture
    assert rain.wiper_1_enabled is True
    assert rain.wiper_1.dataref == "sim/test/wiper1"
    assert abs(rain.wiper_1.start - 0.0) < 1e-6
    assert abs(rain.wiper_1.end - 100.0) < 1e-6
    assert abs(rain.wiper_1.nominal_width - 0.05) < 1e-6
    assert rain.wiper_2_enabled is True
    assert rain.wiper_2.dataref == "sim/test/wiper2"


def test_012_luminance_props():
    # C3: GLOBAL_luminance on the layer (clamped at set time) and the
    # trailing cockpit luminance on the material; the scene version is
    # raised to 1200 for the feature.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    # Set the scene version low first: the import must RAISE it to
    # 1200 for the luminance feature (never lower it).
    saved_version = bpy.context.scene.xplane.version
    try:
        bpy.context.scene.xplane.version = "1000"
        root = run_operator(_synthetic("luminance.obj"))
    finally:
        pass
    layer = root.xplane.layer
    assert layer.luminance_override is True
    assert layer.luminance == 5000, layer.luminance
    assert bpy.context.scene.xplane.version == "1200", (
        bpy.context.scene.xplane.version)
    bpy.context.scene.xplane.version = saved_version
    mats = list(root.data.materials) if root.type == "MESH" else []
    assert mats, "no materials"
    xp = mats[0].xplane
    assert xp.cockpit_feature_use_luminance is True
    assert xp.cockpit_feature_luminance == 1000, xp.cockpit_feature_luminance


def test_012_device_material_feature():
    # C5: ATTR_cockpit_device sets cockpit_feature "device" with the
    # bus bits, channel, auto-adjust and luminance — 0.11.0 only
    # counted the params and exported a plain panel.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    root = run_operator(_synthetic("manip_device.obj"))
    mats = list(root.data.materials) if root.type == "MESH" else []
    assert mats, "no materials"
    xp = mats[0].xplane
    assert xp.cockpit_feature == "device", xp.cockpit_feature
    assert xp.device_name == "GNS430_1", xp.device_name
    assert xp.device_bus_0 is True and xp.device_bus_1 is True, (
        xp.device_bus_0, xp.device_bus_1)
    assert xp.device_bus_2 is False
    assert xp.device_lighting_channel == 1, xp.device_lighting_channel
    assert xp.device_auto_adjust is True
    assert xp.cockpit_feature_use_luminance is True
    assert xp.cockpit_feature_luminance == 2000, xp.cockpit_feature_luminance


def test_012_patch_version_guard():
    # 0.12.2 (DESIGN-0.12.2): the guard is STRUCTURAL, not a version
    # allowlist.  The patch applies to XP2B 4.4.0 and 4.5.0 alike (the
    # seven bone functions it touches are byte-identical), and to any
    # future version whose hook points still match; it refuses only
    # when a hook point is missing or has an incompatible shape.
    # The full runtime proof (faked version (9, 9, 9) still applies;
    # missing/wrong-signature hook refuses with nothing wrapped) lives
    # in work/test_guard_0122.py, one fresh Blender process per case.
    # It cannot run here: this process already applied the patch at
    # addon.register(), and ensure_patched() is idempotent only via
    # its module flag — resetting the flag and calling it again would
    # wrap the hooks a second time.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    from xplane_obj_importer import xplane_patch_xp2b as patch_mod
    import io_xplane2blender as xp  # noqa: F401  (version reported, not gated)
    from io_xplane2blender.xplane_types import xplane_bone
    assert patch_mod.is_patched() is True
    assert patch_mod.patch_state().startswith("applied"), patch_mod.patch_state()
    # No exact-version constant remains: the version is reported, never a gate.
    assert not hasattr(patch_mod, "PATCH_XP2B_VERSION")
    # The real hook points pass the structural check...
    assert patch_mod._hook_points_ok([
        (xplane_bone.XPlaneBone, "writeAnimationPrefix", 1),
        (xplane_bone.XPlaneBone, "writeAnimationSuffix", 1),
        (xplane_bone.XPlaneBone, "getBakeMatrixForAttached", 1),
    ]) is None
    # ...a missing hook point is refused with a reason naming it...
    class _Missing:
        pass
    reason = patch_mod._hook_points_ok([(_Missing, "writeAnimationPrefix", 1)])
    assert reason is not None and "missing" in reason, reason
    # ...and an incompatible signature is refused too.
    class _WrongSig:
        def writeAnimationPrefix(self, a, b, c):
            pass
    reason = patch_mod._hook_points_ok([(_WrongSig, "writeAnimationPrefix", 1)])
    assert reason is not None and "positional" in reason, reason
    assert patch_mod.is_patched() is True


def test_012_patch_status_reported():
    # B2: after an import the root reports the patch status (applied
    # for XP2B 4.5.0) — the export-time hook depends on it.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    root = run_operator(_synthetic("lines.obj"))
    assert root.get("xplane_patch_xp2b", "").startswith("applied"), (
        root.get("xplane_patch_xp2b"))


def test_012_texture_map_conflict_warning():
    # C4: TEXTURE_MAP + TEXTURE_NORMAL together errors the export, so
    # the importer drops TEXTURE_NORMAL (warned) and prefers the
    # TEXTURE_MAP form.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    root = run_operator(_synthetic("texture_map_conflict.obj"))
    layer = root.xplane.layer
    assert layer.texture_map_normal == "map_normal.png", layer.texture_map_normal
    assert layer.texture_map_material_gloss == "map_gloss.png"
    assert layer.texture_normal == "", layer.texture_normal
    notes = json.loads(root.get("xplane_export_compatibility_warnings", "[]"))
    assert any("TEXTURE_NORMAL" in n for n in notes), notes


def test_012_load_center_root_prop():
    # C6: LOAD_CENTER is kept verbatim on the root for the patch's
    # header writer (the 4-token .pol form formats back to the line).
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    root = run_operator(_synthetic("load_center.obj"))
    assert root.get("xplane_load_center") == "37.7749 -122.4194 100 256", (
        root.get("xplane_load_center"))


def test_012_slope_require_layer_props():
    # D1/D2: SLOPE_LIMIT + REQUIRE_WET on the layer; GLOBAL_tint props
    # are set (the line itself never re-exports — XP2B writes it only
    # for instanced scenery — and the import warns about that).
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    root = run_operator(_synthetic("slope_tint.obj"))
    layer = root.xplane.layer
    assert layer.slope_limit is True
    assert abs(layer.slope_limit_min_pitch - -10.0) < 1e-6
    assert abs(layer.slope_limit_max_pitch - 10.0) < 1e-6
    assert abs(layer.slope_limit_min_roll - -15.0) < 1e-6
    assert abs(layer.slope_limit_max_roll - 15.0) < 1e-6
    assert layer.require_surface == "wet", layer.require_surface
    assert layer.tint is True
    assert abs(layer.tint_albedo - 0.5) < 1e-6
    assert abs(layer.tint_emissive - 0.2) < 1e-6
    notes = json.loads(root.get("xplane_export_compatibility_warnings", "[]"))
    assert any("GLOBAL_tint" in n for n in notes), notes


def test_012_package_decals():
    # B4: after a (fake) re-export, the operator copies both .dcl
    # files next to the exported OBJ, byte-identical; a missing source
    # warns and never fails.
    clear_scene()
    src_dir = os.path.join(TMP, "012", "src")
    os.makedirs(src_dir, exist_ok=True)
    for name in ("test1.dcl", "test2.dcl"):
        with open(os.path.join(src_dir, name), "wb") as handle:
            handle.write(f"DCL fake {name}\n".encode())
    root = bpy.data.objects.new("decal_root", None)
    bpy.context.scene.collection.objects.link(root)
    root["xplane_source"] = os.path.join(src_dir, "decal.obj")
    root["xplane_decal_lib_source"] = "test1.dcl"
    root["xplane_decal_lib_source_2"] = "test2.dcl"
    bpy.context.view_layer.objects.active = root
    exp_dir = os.path.join(TMP, "012", "export")
    os.makedirs(exp_dir, exist_ok=True)
    exported = os.path.join(exp_dir, "decal.obj")
    with open(exported, "w") as handle:
        handle.write("I\n800\nOBJ\nDECAL_LIB test1.dcl\nDECAL_LIB test2.dcl\n")
    result = bpy.ops.import_scene.xplane_package_decals(filepath=exported)
    assert result == {"FINISHED"}, result
    for name in ("test1.dcl", "test2.dcl"):
        copied = os.path.join(exp_dir, name)
        assert os.path.isfile(copied), name
        with open(copied, "rb") as handle:
            assert handle.read() == f"DCL fake {name}\n".encode(), name
    # Missing source: warns, still finishes, copies nothing.
    root["xplane_decal_lib_source"] = "no_such.dcl"
    root["xplane_decal_lib_source_2"] = ""
    exp2 = os.path.join(exp_dir, "decal2.obj")
    with open(exp2, "w") as handle:
        handle.write("I\n800\nOBJ\nDECAL_LIB no_such.dcl\n")
    result = bpy.ops.import_scene.xplane_package_decals(filepath=exp2)
    assert result == {"FINISHED"}, result
    assert not os.path.isfile(os.path.join(exp_dir, "no_such.dcl"))


def test_export_compat_notice_xp2b_present():
    # 0.14.0: XP2B present and the patch applies -> the report carries
    # an INFO notice with the detected XP2B version, and the root is
    # tagged "applied".  (Runs last in definition order, after the
    # first _ensure_xp2b() call, so XP2B is registered here.)
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    import io_xplane2blender as xp
    version = ".".join(str(v) for v in xp.bl_info.get("version", (0, 0, 0)))
    path = write("anim/rig_compat_notice.obj", animated_source())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        obj = run_operator(path, import_animations=True)
    assert obj["xplane_export_compatibility"] == "applied", \
        obj.get("xplane_export_compatibility")
    report = buf.getvalue()
    assert f"XPlane2Blender {version} detected" in report, report
    assert "export compatibility active" in report, report


def test_export_compat_notice_patch_refused():
    # 0.14.0: XP2B present but the patch refuses -> a WARNING notice
    # with the real reason, and the import still finishes with export
    # compatibility configured (only the patch hooks are missing, so
    # LINES / LOAD_CENTER / RAIN_friction / THERMAL_source will not
    # export).  Neutered the way the roundtrip suite does
    # (XP_RT_PATCH_OFF): ensure_patched replaced by a stub, plus the
    # cached state reset so the notice sees the refusal, not a stale
    # "applied" from an earlier test in this process.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    import xplane_obj_importer.xplane_patch_xp2b as patch
    real_ensure = patch.ensure_patched
    real_patched = patch._patched
    real_state = patch._patch_state

    def _refuse():
        patch._patch_state = ("skipped: test neuter "
                              "(hook shape mismatch)")
        return False

    patch.ensure_patched = _refuse
    patch._patched = False
    patch._patch_state = "skipped: test neuter (hook shape mismatch)"
    try:
        path = write("anim/rig_compat_refused.obj", animated_source())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            obj = run_operator(path, import_animations=True)
        assert obj["xplane_export_compatibility"] == "applied", \
            obj.get("xplane_export_compatibility")
        report = buf.getvalue()
        assert "could not apply" in report, report
        assert "hook shape mismatch" in report, report
        assert "will not export" in report, report
    finally:
        patch.ensure_patched = real_ensure
        patch._patched = real_patched
        patch._patch_state = real_state


def test_short_light_param_skipped_loud_warning_and_export():
    # 0.14.0 (item 5a): a LIGHT_PARAM short of its LIGHT_PARAM_DEF is
    # SKIPPED — not imported — with a loud warning naming the line and
    # the missing parameter count.  The Level Up 737_lights.obj case:
    # the old verbatim import made XPlane2Blender cancel the WHOLE
    # export (0 bytes) over the one short line.  No parameter value is
    # invented: the light is dropped, the valid lights still export.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    text = HEADER + _tri_text()
    # airplane_generic_sp needs 6 params (R G B INDEX SIZE WIDTH).
    # The first line has 5 (its INDEX token is missing); the second
    # is complete.
    text += ("LIGHT_PARAM airplane_generic_sp 0 0 0 2.40 1.40 0.70 0.6 0.0005\n"
             "LIGHT_PARAM airplane_generic_sp 1 0 0 2.40 1.40 0.70 6 0.6 0.0005\n")
    path = write("014/short_param.obj", text)
    obj = run_operator(path, import_animations=True)
    lights = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    assert len(lights) == 1, [o.name for o in lights]
    warnings = json.loads(obj.get("xplane_animation_warnings", "[]"))
    short = [w for w in warnings
             if "parameter(s) but LIGHT_PARAM_DEF requires" in w]
    assert len(short) == 1, warnings
    assert "Line 8" in short[0], short[0]
    assert "skipped" in short[0].lower(), short[0]
    # The export succeeds (non-empty, no errors) with the valid light.
    from io_xplane2blender.xplane_types import xplane_file
    output = xplane_file.createFileFromBlenderRootObject(
        obj, bpy.context.view_layer).write()
    assert not xplane_file.logger.findErrors(), output
    lines = [" ".join(l.split()) for l in output.splitlines()]
    assert sum(1 for l in lines if l.startswith("LIGHT_PARAM ")) == 1, lines
    assert any("airplane_generic_sp" in l for l in lines)


def test_real_737_lights_obj_reexports():
    # 0.14.0 (item 5a, real file): the Level Up 737_lights.obj — its
    # line 385 is a short airplane_generic_sp (5 of 6 params, missing
    # its INDEX token) — re-exports successfully once the short light
    # is skipped: 25 param lights + 236 spill-custom, non-empty
    # output, no export errors.
    if not _ensure_xp2b():
        raise SkipTest("XPlane2Blender source not found")
    path = ("/home/hatch/workspace/xplane-0.13/aircraft/lu737/objects/"
            "737_lights.obj")
    if os.environ.get("XP_LU737_DIR"):
        path = os.path.join(os.environ["XP_LU737_DIR"], "objects", "737_lights.obj")
    if not os.path.isfile(path):
        raise SkipTest("Level Up 737 staging absent")
    obj = run_operator(path, import_animations=True)
    lights = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    assert len(lights) == 261, len(lights)
    warnings = json.loads(obj.get("xplane_animation_warnings", "[]"))
    short = [w for w in warnings
             if "parameter(s) but LIGHT_PARAM_DEF requires" in w]
    assert len(short) == 1, warnings
    assert "Line 385" in short[0], short[0]
    from io_xplane2blender.xplane_types import xplane_file
    output = xplane_file.createFileFromBlenderRootObject(
        obj, bpy.context.view_layer).write()
    assert not xplane_file.logger.findErrors(), output
    assert len(output) > 0
    lines = [" ".join(l.split()) for l in output.splitlines()]
    assert sum(1 for l in lines
               if l.startswith("LIGHT_PARAM airplane_generic_sp")) == 25, (
        [l for l in lines if l.startswith("LIGHT_PARAM")][:3])
    assert sum(1 for l in lines
               if l.startswith("LIGHT_SPILL_CUSTOM")) == 236, (
        sum(1 for l in lines if l.startswith("LIGHT_SPILL_CUSTOM")))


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
print("\n==== Blender import tests: %d passed, %d failed ====" % (len(RESULTS) - len(failed), len(failed)))
for name, ok, msg in failed:
    print("  FAILED:", name, msg)
sys.exit(1 if failed else 0)
