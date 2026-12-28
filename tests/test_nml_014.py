"""Normal-map full PBR decode tests for 0.14.0 (DESIGN-nml.md, T1/T2/T5).

Run with the XP2B harness (either version; the preview wiring does not
need XPlane2Blender, but the harness is the standard runner):
  run_with_xp2b.sh <4.4.0|4.5.0> work/tests/test_nml_014.py

Fixtures are synthetic OBJs with 1x1 PNGs written with struct/zlib
directly (never saved by Blender — its colour management would change
the bytes), using cpuwolf's proven fixture values.

Checks assert on the node graph (nodes, links, socket defaults) — the
EEVEE emission-hijack render check cpuwolf uses is not possible on this
VM (headless Blender has no libEGL, so no EEVEE render); the wiring
assertions plus the export-neutrality byte proof (T3, separate script
nml_export_compare_014.py) cover the same ground: the graph is what
the importer controls, and the export reads none of it.
"""

import os
import struct
import sys
import tempfile
import traceback
import zlib

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import xplane_obj_importer as addon

addon.register()

TMP = tempfile.mkdtemp(prefix="xp_nml_test_")
RESULTS = []


def bsdf_input(node, key):
    legacy = {"Emission Color": "Emission", "Specular IOR Level": "Specular"}
    return node.inputs[key] if key in node.inputs else node.inputs[legacy[key]]


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
        print("PASS", name)
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, False, f"{exc}"))
        print("FAIL", name, "->", exc)
        traceback.print_exc()


def write_png(rel, rgba=None, rgb=None):
    """A 1x1 PNG with exact channel values (colour type 6 RGBA / 2 RGB)."""
    assert (rgba is None) != (rgb is None)
    path = os.path.join(TMP, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def chunk(typ, data):
        c = typ + data
        return (struct.pack(">I", len(data)) + c
                + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF))

    if rgba is not None:
        raw = b"\x00" + bytes(rgba)
        color_type = 6
    else:
        raw = b"\x00" + bytes(rgb)
        color_type = 2
    data = (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, color_type, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))
    with open(path, "wb") as handle:
        handle.write(data)
    return os.path.basename(path)


HEADER = "I\n800\nOBJ\n"


def quad_obj(header_lines):
    text = HEADER + "".join(header_lines)
    for x, y, z, u, v in ((0, 0, 0, 0, 0), (0, 0, 1, 1, 0),
                         (0, 1, 0, 0, 1), (0, 1, 1, 1, 1)):
        text += f"VT {x} {y} {z} 1 0 0 {u} {v}\n"
    text += "IDX10 0 1 2 1 3 2\nTRIS 0 6\n"
    return text


def write_obj(rel, text):
    path = os.path.join(TMP, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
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


def import_obj(path):
    clear_scene()
    result = bpy.ops.import_scene.xplane_obj(
        filepath=path, automatic_identification=False)
    assert result == {"FINISHED"}, f"operator returned {result}"
    obj = bpy.context.view_layer.objects.active
    assert obj is not None, "no active object"
    mats = [slot.material for slot in obj.material_slots
            if slot.material is not None]
    assert len(mats) == 1, f"expected 1 material, got {len(mats)}"
    return mats[0]


def nodes_by_label(mat):
    return {n.label: n for n in mat.node_tree.nodes if n.label}


def link_into_node(mat, node, socket_name):
    """The link feeding (node, socket_name), or None (by node identity)."""
    for link in mat.node_tree.links:
        if link.to_node == node and link.to_socket.name == socket_name:
            return link
    return None


def link_into(mat, node_label, socket_name):
    """The link feeding (node_label, socket_name), or None."""
    for link in mat.node_tree.links:
        if link.to_node.label == node_label and link.to_socket.name == socket_name:
            return link
    return None


def assert_link(mat, from_label, from_socket, to_label, to_socket):
    link = link_into(mat, to_label, to_socket)
    assert link is not None, f"no link into {to_label}.{to_socket}"
    assert link.from_node.label == from_label, (
        f"{to_label}.{to_socket} fed by {link.from_node.label!r}, "
        f"expected {from_label!r}")
    assert link.from_socket.name == from_socket, (
        f"{to_label}.{to_socket} fed by socket {link.from_socket.name!r}, "
        f"expected {from_socket!r}")
    return link


def assert_math_link(mat, from_node, from_socket, math_node, input_index):
    """A link into a Math node's input *index* (its sockets are named
    'Value'/'Value_001', not '0'/'1')."""
    target = math_node.inputs[input_index]
    link = next((l for l in mat.node_tree.links
                 if l.to_socket == target), None)
    assert link is not None, (
        f"no link into {math_node.label}.inputs[{input_index}]")
    assert link.from_node == from_node, (
        f"{math_node.label}.inputs[{input_index}] fed by "
        f"{link.from_node.label!r}, expected {from_node.label!r}")
    assert link.from_socket.name == from_socket, (
        f"fed by socket {link.from_socket.name!r}, expected {from_socket!r}")
    return link


def assert_no_link(mat, to_label, socket_name):
    link = link_into(mat, to_label, socket_name)
    assert link is None, (
        f"unexpected link into {to_label}.{socket_name} from "
        f"{link.from_node.label}.{link.from_socket.name}")


def bsdf(mat):
    nodes = mat.node_tree.nodes
    found = nodes.get("Principled BSDF")
    assert found is not None, "no Principled BSDF"
    return found


def assert_noncolor(mat, label):
    nodes = nodes_by_label(mat)
    img_node = nodes.get(label)
    assert img_node is not None, f"no image node {label!r}"
    assert img_node.image is not None, f"image node {label!r} has no image"
    assert img_node.image.colorspace_settings.name == "Non-Color", (
        f"{label!r} colorspace is "
        f"{img_node.image.colorspace_settings.name!r}, expected 'Non-Color'")


# ---------------------------------------------------------------------------
# Fixtures (cpuwolf's values, DESIGN-nml.md §7 T1)
# ---------------------------------------------------------------------------

CLASSIC = (128, 128, 255, 255)      # legacy: R,G normal, B=Z=1.0, A=spec 1.0
METALNESS = (128, 128, 229, 64)     # R,G normal, B metal ~0.898, A gloss ~0.251
MAP_NORMAL = (153, 102, 0, 255)     # R,G normal, B=0 (the inside-out trap)
MATERIAL = (51, 204, 0, 255)        # R metal 0.2, G gloss 0.8
GLOSS = (204, 0, 0, 255)            # R gloss 0.8


def test_mode_a_legacy_unchanged():
    """T1 mode A: plain TEXTURE_NORMAL keeps the 0.13.0 wiring verbatim."""
    nml = write_png("a/test_NML.png", rgba=CLASSIC)
    path = write_obj("a/quad.obj", quad_obj([
        f"TEXTURE_NORMAL {nml}\n",
        "GLOBAL_specular 1.0\n",
    ]))
    mat = import_obj(path)
    assert_noncolor(mat, "X-Plane Normal / Specular")
    # Raw RGB straight into the Normal Map (Z == B/255 == 1.0 here).
    nodes = nodes_by_label(mat)
    nmap = next((n for n in mat.node_tree.nodes
                 if n.bl_idname == "ShaderNodeNormalMap"), None)
    assert nmap is not None, "no Normal Map node"
    link = link_into_node(mat, nmap, "Color")
    assert link is not None and link.from_node.label == "X-Plane Normal / Specular", (
        "Normal Map Color not fed by the normal image")
    # Alpha x master level into Specular IOR Level (0.13.0 behaviour).
    mult = nodes.get("NML alpha x specular")
    assert mult is not None, "no 'NML alpha x specular' node"
    assert mult.operation == "MULTIPLY"
    assert abs(mult.inputs[1].default_value - 1.0) < 1e-6, (
        f"spec multiplier is {mult.inputs[1].default_value}, expected 1.0")
    ntex_node = nodes.get("X-Plane Normal / Specular")
    assert ntex_node is not None
    assert_math_link(mat, ntex_node, "Alpha", mult, 0)
    b = bsdf(mat)
    spec_link = [l for l in mat.node_tree.links
                 if l.to_node == b and l.to_socket == bsdf_input(b, "Specular IOR Level")]
    assert len(spec_link) == 1 and spec_link[0].from_node == mult, (
        "Specular IOR Level not fed by the alpha multiplier")
    # Metallic 0.0 unlinked; Roughness uniform (1 - shiny == 1.0) unlinked.
    assert b.inputs["Metallic"].default_value == 0.0
    assert not b.inputs["Metallic"].is_linked
    assert not b.inputs["Roughness"].is_linked
    assert abs(b.inputs["Roughness"].default_value - 1.0) < 1e-6
    # No split/combine nodes in legacy mode.
    assert not any(n.bl_idname in ("ShaderNodeSeparateColor",
                                    "ShaderNodeCombineColor")
                   for n in mat.node_tree.nodes), "split/combine in mode A"


def test_mode_b_metalness_full_decode():
    """T1 mode B: TEXTURE_NORMAL + NORMAL_METALNESS decodes all channels."""
    nml = write_png("b/test_NML.png", rgba=METALNESS)
    path = write_obj("b/quad.obj", quad_obj([
        f"TEXTURE_NORMAL {nml}\n",
        "NORMAL_METALNESS\n",
        "GLOBAL_specular 1.0\n",
    ]))
    mat = import_obj(path)
    assert_noncolor(mat, "X-Plane Normal / Specular")
    nodes = nodes_by_label(mat)
    split = nodes.get("XP normal split")
    combine = nodes.get("XP normal Z=1")
    assert split is not None and split.bl_idname == "ShaderNodeSeparateColor"
    assert combine is not None and combine.bl_idname == "ShaderNodeCombineColor"
    assert abs(combine.inputs["Blue"].default_value - 1.0) < 1e-6, (
        "Combine Blue is not 1.0 (Z rebuild)")
    assert_link(mat, "X-Plane Normal / Specular", "Color",
                "XP normal split", "Color")
    assert_link(mat, "XP normal split", "Red", "XP normal Z=1", "Red")
    assert_link(mat, "XP normal split", "Green", "XP normal Z=1", "Green")
    nmap = next((n for n in mat.node_tree.nodes
                 if n.bl_idname == "ShaderNodeNormalMap"), None)
    assert nmap is not None
    nmap_link = link_into_node(mat, nmap, "Color")
    assert nmap_link is not None and nmap_link.from_node == combine, (
        "Normal Map Color not fed by the Z-rebuild Combine node")
    b = bsdf(mat)
    # B -> Metallic (229/255 ~ 0.898).
    metal_link = [l for l in mat.node_tree.links
                  if l.to_node == b and l.to_socket.name == "Metallic"]
    assert len(metal_link) == 1, "Metallic not linked"
    assert metal_link[0].from_node == split
    assert metal_link[0].from_socket.name == "Blue"
    # 1 - Alpha -> Roughness (1 - 64/255 ~ 0.749).
    gloss = nodes.get("XP gloss -> roughness")
    assert gloss is not None, "no gloss->roughness node"
    assert gloss.operation == "SUBTRACT"
    assert abs(gloss.inputs[0].default_value - 1.0) < 1e-6
    ntex_node = nodes.get("X-Plane Normal / Specular")
    assert ntex_node is not None
    assert_math_link(mat, ntex_node, "Alpha", gloss, 1)
    rough_link = [l for l in mat.node_tree.links
                  if l.to_node == b and l.to_socket.name == "Roughness"]
    assert len(rough_link) == 1 and rough_link[0].from_node == gloss
    # No alpha -> Specular link in metalness mode (alpha is gloss here).
    assert not bsdf_input(b, "Specular IOR Level").is_linked
    assert "NML alpha x specular" not in nodes


def test_mode_b_no_alpha_falls_back_to_uniform():
    """T2: a 24-bit RGB _NML has no gloss channel — no gloss link."""
    nml = write_png("b2/test_NML.png", rgb=(128, 128, 229))
    path = write_obj("b2/quad.obj", quad_obj([
        f"TEXTURE_NORMAL {nml}\n",
        "NORMAL_METALNESS\n",
        "GLOBAL_specular 1.0\n",
        "ATTR_shiny_rat 0.2\n",
    ]))
    mat = import_obj(path)
    nodes = nodes_by_label(mat)
    # Z rebuild and B -> Metallic still apply (RGB channels exist).
    assert "XP normal split" in nodes and "XP normal Z=1" in nodes
    b = bsdf(mat)
    assert b.inputs["Metallic"].is_linked, "Metallic link lost on RGB _NML"
    # No gloss link: Roughness stays the uniform 1 - shiny == 0.8 default.
    assert "XP gloss -> roughness" not in nodes, (
        "gloss linked from an image with no alpha channel")
    assert not b.inputs["Roughness"].is_linked
    assert abs(b.inputs["Roughness"].default_value - 0.8) < 1e-6, (
        f"Roughness default {b.inputs['Roughness'].default_value}, "
        "expected uniform 0.8")


def test_mode_c1_material_gloss():
    """T1 mode C1: TEXTURE_MAP normal + material_gloss."""
    nrm = write_png("c1/norm.png", rgba=MAP_NORMAL)
    mgl = write_png("c1/mat.png", rgba=MATERIAL)
    path = write_obj("c1/quad.obj", quad_obj([
        f"TEXTURE_MAP normal {nrm}\n",
        f"TEXTURE_MAP material_gloss {mgl}\n",
        "GLOBAL_specular 1.0\n",
    ]))
    mat = import_obj(path)
    assert_noncolor(mat, "X-Plane Normal (R,G)")
    nodes = nodes_by_label(mat)
    assert "XP normal split" in nodes and "XP normal Z=1" in nodes
    assert abs(nodes["XP normal Z=1"].inputs["Blue"].default_value - 1.0) < 1e-6
    assert_link(mat, "X-Plane Normal (R,G)", "Color", "XP normal split", "Color")
    b = bsdf(mat)
    metal_link = [l for l in mat.node_tree.links
                  if l.to_node == b and l.to_socket.name == "Metallic"]
    assert len(metal_link) == 1, "Metallic not linked in C1"
    assert metal_link[0].from_node.label == "XP material split"
    assert metal_link[0].from_socket.name == "Red"
    assert_link(mat, "X-Plane Material (R metal, G gloss)", "Color",
                "XP material split", "Color")
    gloss = nodes.get("XP gloss -> roughness")
    assert gloss is not None and gloss.operation == "SUBTRACT"
    assert_math_link(mat, nodes["XP material split"], "Green", gloss, 1)
    rough_link = [l for l in mat.node_tree.links
                  if l.to_node == b and l.to_socket.name == "Roughness"]
    assert len(rough_link) == 1 and rough_link[0].from_node == gloss
    assert not bsdf_input(b, "Specular IOR Level").is_linked
    assert "NML alpha x specular" not in nodes
    assert_noncolor(mat, "X-Plane Material (R metal, G gloss)")


def test_mode_c2_gloss_only():
    """T1 mode C2: TEXTURE_MAP normal + gloss file (no metal channel)."""
    nrm = write_png("c2/norm.png", rgba=MAP_NORMAL)
    gls = write_png("c2/gloss.png", rgba=GLOSS)
    path = write_obj("c2/quad.obj", quad_obj([
        f"TEXTURE_MAP normal {nrm}\n",
        f"TEXTURE_MAP gloss {gls}\n",
    ]))
    mat = import_obj(path)
    nodes = nodes_by_label(mat)
    assert "XP normal split" in nodes and "XP normal Z=1" in nodes
    b = bsdf(mat)
    assert not b.inputs["Metallic"].is_linked
    assert b.inputs["Metallic"].default_value == 0.0
    gloss = nodes.get("XP gloss -> roughness")
    assert gloss is not None and gloss.operation == "SUBTRACT"
    # Gloss file: its RED channel feeds the subtract, via a split node.
    rough_link = [l for l in mat.node_tree.links
                  if l.to_node == b and l.to_socket.name == "Roughness"]
    assert len(rough_link) == 1 and rough_link[0].from_node == gloss
    src = [l for l in mat.node_tree.links if l.to_node == gloss]
    assert len(src) == 1, "gloss subtract has no single input"
    assert src[0].from_node.label == "XP gloss split", src[0].from_node.label
    assert src[0].from_socket.name == "Red", src[0].from_socket.name
    assert_link(mat, "X-Plane Gloss", "Color", "XP gloss split", "Color")
    assert not bsdf_input(b, "Specular IOR Level").is_linked


def test_mode_c0_normal_only():
    """T1 mode C0: TEXTURE_MAP normal alone — Z rebuild, nothing else."""
    nrm = write_png("c0/norm.png", rgba=MAP_NORMAL)
    path = write_obj("c0/quad.obj", quad_obj([
        f"TEXTURE_MAP normal {nrm}\n",
        "ATTR_shiny_rat 0.3\n",
    ]))
    mat = import_obj(path)
    nodes = nodes_by_label(mat)
    assert "XP normal split" in nodes and "XP normal Z=1" in nodes
    b = bsdf(mat)
    assert not b.inputs["Metallic"].is_linked
    assert not b.inputs["Roughness"].is_linked
    assert abs(b.inputs["Roughness"].default_value - 0.7) < 1e-6, (
        "Roughness should stay the uniform 1 - shiny default")
    assert not bsdf_input(b, "Specular IOR Level").is_linked


def test_no_normal_map_regression():
    """T5: no normal map at all — no new nodes appear."""
    path = write_obj("nonml/quad.obj", quad_obj([]))
    mat = import_obj(path)
    assert not any(n.bl_idname == "ShaderNodeNormalMap"
                   for n in mat.node_tree.nodes), "Normal Map node without a map"
    assert not any((n.label or "").startswith("XP normal")
                   or (n.label or "").startswith("XP gloss")
                   or (n.label or "").startswith("XP material")
                   for n in mat.node_tree.nodes), "XP decode nodes without a map"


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
print("\n==== NML 0.14.0 tests: %d passed, %d failed ===="
      % (len(RESULTS) - len(failed), len(failed)))
for name, ok, msg in failed:
    print("  FAILED:", name, msg)
sys.exit(1 if failed else 0)
