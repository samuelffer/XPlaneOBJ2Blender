"""Blender 4.1 --factory-startup -b -P tests/test_controller.py -- [real OBJ ...]"""
import os
from pathlib import Path
import sys
import tempfile
import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
bpy.ops.preferences.addon_enable(module="io_xplane2blender")
from io_xplane2blender.xplane_types import xplane_file
import xplane_obj_importer as addon
addon.register()
from xplane_obj_importer import controller as c
from xplane_obj_importer.blender_import import import_file

ctx = bpy.context
scene = ctx.scene
ops = bpy.ops.xplane_obj


def export(root):
    output = xplane_file.createFileFromBlenderRootObject(root, ctx.view_layer).write()
    assert output and not xplane_file.logger.findErrors()
    # XP2B may alternate between 0 and -0 even in two control exports.
    import re
    return re.sub(r"(?<!\S)-0(?=\s|$)", "0", output)


def pose(names):
    ctx.view_layer.update()
    return [(name, tuple(getattr(scene.objects[name], fc.data_path)[fc.array_index]
                         for fc in c._curves(scene.objects[name]))) for name in names]


def check(path):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    c._forget()
    result = import_file(ctx, str(path), import_animations=True, use_textures=False)
    root = result.object
    groups = c._groups(scene)
    assert groups, path
    scene.frame_set(13)
    baseline = export(root)
    scene.frame_set(13)
    assert export(root) == baseline, "control export changed"
    scene.frame_set(13)
    rows = ctx.window_manager.xplane_obj_sliders
    for group in groups:
        ops.preview_group(group=group)
    controls = [row for row in rows if row.group in groups and row.path in groups[row.group]]
    assert len(controls) == sum(map(len, groups.values()))
    targets = []
    for i, row in enumerate(controls[:4]):
        names = groups[row.group][row.path]
        frame = 100 if i == 0 else i * 21
        scene.frame_set(frame)
        targets.append((row, names, frame, pose(names)))
    scene.frame_set(13)
    names = [n for _, ns, _, _ in targets for n in ns]
    initial = pose(names)

    def preview():
        for row, _, frame, _ in targets:
            row.position = frame * 100 / row.last
        assert scene.frame_current == 13
        for row, ns, _, expected in targets:
            actual = pose(ns)
            for (name, a), (_, b) in zip(actual, expected):
                assert all(abs(x-y) < 0.00001 for x, y in zip(a,b)), (name, a, b)
        assert initial != pose(names)

    preview()
    ops.preview_reset()
    assert pose(names) == initial and not c._original
    preview()
    scene.frame_set(15)
    assert not c._original
    scene.frame_set(13)
    preview()
    during = export(root)
    assert not c._original
    assert during == baseline, "export changed during preview"
    scene.frame_set(13)
    preview()
    ops.preview_reset()
    assert export(root) == baseline
    print("CONTROLLER PASS", path.name, len(controls), "paths", len(baseline), "chars")


with tempfile.TemporaryDirectory() as tmp:
    fixture = ROOT / "test/synthetic/detent.obj"
    text = fixture.read_text().replace("sim/test/detent", "vendor/unit/a[0]", 2)
    f = Path(tmp) / "custom.obj"
    f.write_text(text)
    check(f)
    for filename in sys.argv[sys.argv.index("--")+1:]:
        check(Path(filename))
    scene.frame_set(13)
    group, paths = next(iter(c._groups(scene).items()))
    row = next(r for r in ctx.window_manager.xplane_obj_sliders if r.path in paths)
    row.position = 80
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"preview.blend"), copy=True)
    assert not c._original
    row.position = 25
    addon.unregister()
    assert not c._original and c._restore not in bpy.app.handlers.frame_change_pre
    addon.register()
    addon.unregister()
    print("SAVE AND UNREGISTER PASS")
