"""Blender 4.1 -b --factory-startup -P tests/test_static_model.py -- [aircraft.acf]"""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import bpy

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
bpy.ops.preferences.addon_enable(module="io_xplane2blender")
import xplane_obj_importer as addon
addon.register()
from xplane_obj_importer.controller import XPLANE_PT_dataref_controller as panel


def check_header():
    for width, scale in ((200, 1), (240, 1), (360, 1), (480, 2)):
        labels = []
        fake = SimpleNamespace(layout=SimpleNamespace(label=lambda text: labels.append(text)))
        ctx = SimpleNamespace(region=SimpleNamespace(width=width),
                              preferences=SimpleNamespace(system=SimpleNamespace(ui_scale=scale)))
        panel.draw_header(fake, ctx)
        assert len(labels) == 1 and labels[0].endswith("(Beta)")
        if width / scale < 285:
            assert "Animation" not in labels[0]
        else:
            assert "Dataref Animation Controller" in labels[0]


def check_static(path, textured=True):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    actions = len(bpy.data.actions)
    acf = path.suffix == ".acf"
    op = bpy.ops.import_scene.xplane_acf if acf else bpy.ops.import_scene.xplane_obj
    assert op(filepath=str(path), automatic_identification=False) == {"FINISHED"}
    objects = list(bpy.context.scene.objects)
    assert objects and all(o.type == "MESH" for o in objects), [(o.name,o.type) for o in objects if o.type!="MESH"]
    assert all(not o.animation_data for o in objects)
    assert len(bpy.data.actions) == actions
    assert any(o.data.uv_layers and o.data.materials for o in objects)
    images = {node.image.name for o in objects for mat in o.data.materials if mat and mat.use_nodes
              for node in mat.node_tree.nodes if node.type == "TEX_IMAGE" and node.image}
    if acf and textured:
        assert images
    print("STATIC PASS", path.name, len(objects), "meshes", len(images), "images",
          sum(len(o.data.polygons) for o in objects), "faces")


check_header()
for name in ("landing_gear.obj", "detent.obj"):
    check_static(root / "test/synthetic" / name)
with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)
    source = (root / "test/synthetic/landing_gear.obj").read_text()
    source = source.replace("TRIS 0 3", "TRIS 0 3\nATTR_draw_disable\n"
                            "ATTR_manip_command hand sim/test/toggle Toggle\nTRIS 0 3")
    mesh = base / "body.obj"
    mesh.write_text(source)
    (base / "lights.obj").write_text("I\n800\nOBJ\nLIGHT_NAMED airplane_beacon 0 0 0\n")
    acf = base / "static.acf"
    acf.write_text("A\n1100\nACF\nP _obja/count 2\n"
                   "P _obja/0/_v10_att_file_stl body.obj\nP _obja/0/_obj_flags 64\n"
                   "P _obja/0/_v10_att_y_acf_prt_ref -4.4\n"
                   "P _obja/1/_v10_att_file_stl lights.obj\nP _obja/1/_obj_flags 64\n")
    check_static(acf, textured=False)
    assert sum(len(o.data.polygons) for o in bpy.context.scene.objects) == 1
    assert any(abs(o.location.z + 1.34112) < 1e-5 for o in bpy.context.scene.objects)
    from xplane_obj_importer.parser import parse_xplane_obj
    assert parse_xplane_obj(str(mesh)).hidden_manip_triangles == 1
    assert parse_xplane_obj(str(mesh), preserve_clickspots=False).hidden_manip_triangles == 0
    assert parse_xplane_obj(str(mesh), preserve_clickspots=False, include_hidden=True).hidden_manip_triangles == 1
if "--" in sys.argv:
    for path in sys.argv[sys.argv.index("--")+1:]:
        check_static(Path(path))
addon.unregister()
