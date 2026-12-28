"""Install-and-import check for a packaged ZIP, run inside a clean Blender.

Usage (normally driven by tools/verify_delivery.py or run by hand):

  Legacy ZIP (Blender 4.1, and also valid on 4.2+ with legacy add-ons):
    set BLENDER_USER_CONFIG / BLENDER_USER_SCRIPTS to empty temp folders
    blender --background --factory-startup --python tests/test_install.py -- ^
        legacy <zip> <sample.obj>

  Extension ZIP (Blender 4.2+), installed beforehand with:
    blender --command extension install-file -r user_default -e <zip>
    blender --background --factory-startup --python tests/test_install.py -- ^
        extension <zip> <sample.obj> bl_ext.user_default.xplane_obj_importer
"""

import os
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
mode, zip_path, sample_obj = args[0], args[1], args[2]
module_name = args[3] if len(args) > 3 else "xplane_obj_importer"


def fail(msg):
    print("INSTALL-CHECK FAILED:", msg)
    sys.exit(1)


if mode == "legacy":
    res = bpy.ops.preferences.addon_install(filepath=zip_path, overwrite=True)
    if res != {"FINISHED"}:
        fail(f"addon_install returned {res}")
    res = bpy.ops.preferences.addon_enable(module=module_name)
    if res != {"FINISHED"}:
        fail(f"addon_enable returned {res}")

addon = sys.modules.get(module_name)
if addon is None:
    # Python may expose extension packages under their short name as well.
    try:
        res = bpy.ops.preferences.addon_enable(module=module_name)
    except Exception as exc:  # noqa: BLE001
        fail(f"could not enable {module_name}: {exc}")
    candidates = [m for name, m in sys.modules.items() if name.endswith("xplane_obj_importer")]
    if not candidates:
        fail(f"module {module_name} not found after enabling")
    addon = candidates[0]

addon_file = getattr(addon, "__file__", "")
prefs = bpy.context.preferences
if module_name not in prefs.addons:
    fail(f"{module_name} is not in enabled add-ons: {list(prefs.addons.keys())}")
if mode == "extension" and "extensions" not in addon_file.replace("\\", "/"):
    # Not fatal by itself, but the extension must load from the extensions repo.
    print("WARNING: extension loaded from unexpected path:", addon_file)

if not hasattr(bpy.types, "IMPORT_SCENE_OT_xplane_obj"):
    fail("operator class is not registered")
if not hasattr(bpy.types, "IMPORT_SCENE_OT_xplane_acf"):
    fail("ACF operator class is not registered")
rna = bpy.ops.import_scene.xplane_obj.get_rna_type()
if rna.identifier != "IMPORT_SCENE_OT_xplane_obj":
    fail(f"unexpected operator rna: {rna.identifier}")
for prop in ("filepath", "use_textures", "apply_animation_pose", "include_hidden",
             "evaluate_keyframes", "animation_value", "import_animations"):
    if prop not in rna.properties:
        fail(f"operator is missing property {prop}")

# The menu callback must register our operator text in File > Import.
# Legacy add-ons use the module name directly; 4.2+ extensions live under
# bl_ext.<repo>.<id>, so import the submodule relative to the enabled add-on.
import importlib  # noqa: E402

bi = importlib.import_module(addon.__name__ + ".blender_import")


class _FakeLayout:
    def __init__(self):
        self.calls = []

    def operator(self, idname, text=None, **kwargs):
        self.calls.append((idname, text))

    def separator(self):
        self.calls.append(("separator", None))


class _FakeMenu:
    def __init__(self):
        self.layout = _FakeLayout()


fake = _FakeMenu()
bi._menu_func_import(fake, None)
if fake.layout.calls != [("import_scene.xplane_obj", "X-Plane OBJ (.obj)"),
                         ("import_scene.xplane_acf", "X-Plane Aircraft (.acf)")]:
    fail(f"unexpected import menu entry: {fake.layout.calls}")

# Check the installed operator labels and conditional layout in both dialogs.
from types import SimpleNamespace


class _SettingsLayout:
    def __init__(self):
        self.fields = []

    def column(self, **kwargs):
        return self

    def box(self):
        return self

    def prop(self, operator, key, **kwargs):
        if key == "import_animations":
            assert kwargs.get("invert_checkbox") and kwargs.get("text") == "Static Model"
        self.fields.append(key)


for aircraft, op in ((False, bpy.ops.import_scene.xplane_obj),
                     (True, bpy.ops.import_scene.xplane_acf)):
    props = op.get_rna_type().properties
    assert props["automatic_identification"].name == "Automatic Configuration"
    assert props["import_vrconfig"].name == "Import VR Configuration"
    assert "include_wreckage" not in props
    if aircraft:
        assert props["include_unreferenced"].default
    for auto, expanded, rig in ((True, True, False), (False, True, False), (False, True, True), (True, False, False)):
        layout = _SettingsLayout()
        settings = SimpleNamespace(layout=layout, automatic_identification=auto,
                                   show_geometry=expanded, show_options=expanded,
                                   import_animations=rig, apply_animation_pose=True,
                                   evaluate_keyframes=True)
        bi._draw_import_settings(settings, aircraft=aircraft)
        assert all(key in props for key in layout.fields)
        assert not {"animation_value", "evaluate_keyframes", "apply_animation_pose"}.intersection(layout.fields)
        assert ("import_animations" in layout.fields) == (not auto)
        assert ("use_textures" in layout.fields) == expanded
        assert ("import_vrconfig" in layout.fields) == (expanded and (auto or rig))
        assert ("include_unreferenced" in layout.fields) == (aircraft and expanded)
        assert ("place_by_acf_offsets" in layout.fields) == (aircraft and expanded)

# Import a real model through the freshly installed add-on (manual static
# mode, as in 0.7.0 — the operator default is automatic identification).
if not os.path.isfile(sample_obj):
    fail("sample obj not found: " + sample_obj)
before = set(bpy.data.objects)
res = bpy.ops.import_scene.xplane_obj(filepath=sample_obj, automatic_identification=False)
if res != {"FINISHED"}:
    fail(f"import operator returned {res}")
obj = bpy.context.view_layer.objects.active
if obj is None or obj.type != "MESH" or obj in before:
    fail("no imported mesh object became active")
if len(obj.data.polygons) < 1000:
    fail(f"too few polygons imported: {len(obj.data.polygons)}")
if not obj.data.has_custom_normals or not obj.data.uv_layers:
    fail("custom normals or UV layer missing")
imgs = [n.image for m in obj.data.materials for n in m.node_tree.nodes
        if n.bl_idname == "ShaderNodeTexImage" and n.image is not None]
# The texture check only applies when the sample ships textures next to
# it (the VM test models do not); otherwise the missing-texture warning
# path is the expected behaviour.
sample_dir = os.path.dirname(os.path.abspath(sample_obj))
has_textures = any(f.lower().endswith((".png", ".dds", ".tga", ".jpg", ".jpeg"))
                   for f in os.listdir(sample_dir))
if has_textures and not imgs:
    fail("no texture image loaded from the real model")

# Beta rig import through the installed add-on: keyed parts become an Empty
# hierarchy with Actions, starting on the rest pose at frame 0.
res = bpy.ops.import_scene.xplane_obj(filepath=sample_obj, import_animations=True,
                                      automatic_identification=False)
if res != {"FINISHED"}:
    fail(f"rig import operator returned {res}")
rig_obj = bpy.context.view_layer.objects.active
if rig_obj is None or rig_obj.get("xplane_animation_import") != "beta":
    fail("rig import did not mark the active object as an animation rig")
animated = [o for o in bpy.context.scene.objects if o.type == "EMPTY" and o.get("xplane_animated")]
rig_actions = [a for a in bpy.data.actions if a.name.endswith("_Action")]
if not animated or len(rig_actions) < len(animated):
    fail(f"rig import produced {len(animated)} animated empties and {len(rig_actions)} Actions")
if bpy.context.scene.frame_current != 0 or bpy.context.scene.frame_end < 100:
    fail(f"rig scene frames are wrong: {bpy.context.scene.frame_current}/{bpy.context.scene.frame_end}")
print("  rig import:", len(animated), "animated nodes,", len(rig_actions), "Actions,",
      rig_obj.get("xplane_animation_meshes"), "meshes")

# 0.8.0: automatic identification through the installed add-on.
res = bpy.ops.import_scene.xplane_obj(filepath=sample_obj, automatic_identification=True)
if res != {"FINISHED"}:
    fail(f"auto import operator returned {res}")
auto_obj = bpy.context.view_layer.objects.active
if auto_obj is None or not auto_obj.get("xplane_auto_identification"):
    fail("auto import did not record xplane_auto_identification")
print("  auto import:", auto_obj.name,
      "rig" if auto_obj.get("xplane_auto_rig") else "static",
      "cockpit" if auto_obj.get("xplane_auto_cockpit") else "aircraft")

# Check the packaged panel in a clean profile without XP2B.
controller = importlib.import_module(addon.__name__ + ".controller")
assert bpy.types.XPLANE_PT_dataref_controller.bl_category == "X-Plane"
groups = controller._groups(bpy.context.scene)
assert groups
for group in groups:
    bpy.ops.xplane_obj.preview_group(group=group)
sliders = bpy.context.window_manager.xplane_obj_sliders
assert len(sliders) == sum(map(len, groups.values()))
sliders[0].position = 50
assert controller._original and sliders[0].position == 50
bpy.ops.xplane_obj.preview_reset()
assert not controller._original and sliders[0].position == 0
print("CONTROLLER INSTALL PASS", len(sliders))

print("INSTALL-CHECK OK mode=%s module=%s file=%s" % (mode, module_name, addon_file))
print("  imported", obj.name, "polygons", len(obj.data.polygons), "materials",
      [m.name for m in obj.data.materials], "images", [i.name for i in imgs])
