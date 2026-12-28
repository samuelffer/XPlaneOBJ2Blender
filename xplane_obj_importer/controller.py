"""Temporary per-dataref timeline scrubbing for imported OBJ8 rigs (Blender 3.6-4.5)."""

from collections import defaultdict

import bpy
from bpy.app.handlers import persistent
from bpy.props import CollectionProperty, FloatProperty, StringProperty

# Store no preview settings on the rig or in the .blend. The index contains
# names, not RNA references that could become invalid after undo or file load.
_index = {}
_original = {}
_positions = {}
_open = set()
_sections = set()
_CHANNELS = {"keyed_rot": "rotation_axis_angle", "keyed_trans": "location"}


def _groups(scene):
    key = (scene.as_pointer(), len(scene.objects))
    if key not in _index:
        groups = defaultdict(lambda: defaultdict(list))
        for obj in scene.objects:
            if obj.type != "EMPTY" or obj.library:
                continue
            path = obj.get("xplane_dataref")
            if (not isinstance(path, str) or not path or
                    obj.get("xplane_node_kind") not in _CHANNELS or
                    not obj.animation_data or not obj.animation_data.action):
                continue
            group = path.rpartition("/")[0] or "Other"
            groups[group][path].append(obj.name)
        _index.clear()
        _index[key] = groups
    return _index[key]


def _curves(obj):
    channel = _CHANNELS.get(obj.get("xplane_node_kind"))
    action = obj.animation_data and obj.animation_data.action
    if action and channel:
        for curve in action.fcurves:
            if (curve.data_path == channel and not curve.mute and
                    curve.array_index in (range(3) if channel == "location" else (0,))):
                yield curve


def _get_position(row):
    scene = bpy.context.scene
    if not scene:
        return 0.0
    return _positions.get((scene.as_pointer(), row.path),
                          min(100.0, max(0.0, scene.frame_current_final * 100 / row.last)))


def _set_position(row, value):
    scene = bpy.context.scene
    if not scene or scene.as_pointer() != int(row.scene_id or 0):
        return
    names = _groups(scene).get(row.group, {}).get(row.path, ())
    frame = value * row.last / 100
    for name in names:
        obj = scene.objects.get(name)
        if not obj or obj.get("xplane_dataref") != row.path:
            continue
        for curve in _curves(obj):
            attr, axis = curve.data_path, curve.array_index
            key = (obj.as_pointer(), attr, axis)
            channel = getattr(obj, attr)
            if key not in _original:
                _original[key] = (obj, channel[axis])
            channel[axis] = curve.evaluate(frame)
    _positions[scene.as_pointer(), row.path] = value


@persistent
def _restore(*args):
    # XP2B sets the scene frame before sampling. Release the preview before
    # evaluation, including when the requested frame equals the current one.
    if not _original and not _positions:
        return
    _positions.clear()
    while _original:
        (_, attr, axis), (obj, value) = _original.popitem()
        try:
            getattr(obj, attr)[axis] = value
        except (ReferenceError, RuntimeError):
            pass  # removed or made read-only while previewing


@persistent
def _forget(*args):
    _restore()
    _index.clear()
    _open.clear()
    _sections.clear()


@persistent
def _invalidate(scene, depsgraph):
    if _index and depsgraph.id_type_updated("COLLECTION"):
        _index.clear()


class XPLANE_PG_preview_slider(bpy.types.PropertyGroup):
    path: StringProperty(options={"SKIP_SAVE"})
    group: StringProperty(options={"SKIP_SAVE"})
    scene_id: StringProperty(options={"SKIP_SAVE"})
    last: FloatProperty(default=100, min=1, options={"SKIP_SAVE"})
    position: FloatProperty(
        name="Animation", description="Scrub this dataref from frame 0 to the end of its preview",
        subtype="PERCENTAGE", min=0, max=100, precision=2, options={"SKIP_SAVE"},
        get=_get_position, set=_set_position)


class XPLANE_OT_preview_group(bpy.types.Operator):
    bl_idname = "xplane_obj.preview_group"
    bl_label = "Expand or Collapse Dataref Group"
    bl_options = {"INTERNAL"}
    group: StringProperty()
    section: bpy.props.BoolProperty(default=False)
    refresh: bpy.props.BoolProperty(default=False)

    @classmethod
    def description(cls, context, properties):
        return properties.group or cls.bl_label

    def execute(self, context):
        scene = context.scene
        sid = str(scene.as_pointer())
        key = (sid, self.group)
        if self.section:
            _sections.symmetric_difference_update({key})
            if context.area:
                context.area.tag_redraw()
            return {"FINISHED"}
        rows = context.window_manager.xplane_obj_sliders
        for i in reversed(range(len(rows))):
            if rows[i].scene_id == sid and rows[i].group == self.group:
                rows.remove(i)
        if key in _open and not self.refresh:
            _open.remove(key)
        else:
            _open.add(key)
            paths = _groups(scene).get(self.group, {})
            for path, names in sorted(paths.items()):
                row = rows.add()
                row.path, row.group, row.scene_id = path, self.group, sid
                # Detents and dense keys can extend the regular 0..100 timeline.
                row.last = max([100.0] + [
                    fc.range()[1] for name in names if scene.objects.get(name)
                    for fc in _curves(scene.objects[name])])
        if context.area:
            context.area.tag_redraw()
        return {"FINISHED"}


class XPLANE_OT_preview_reset(bpy.types.Operator):
    bl_idname = "xplane_obj.preview_reset"
    bl_label = "Reset to Timeline"
    bl_description = "Release all slider overrides and restore the current timeline pose"

    def execute(self, context):
        _restore()
        if context.area:
            context.area.tag_redraw()
        return {"FINISHED"}


class XPLANE_PT_dataref_controller(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "X-Plane"

    # Region.width is read-only. Use one label so the beta marker cannot
    # overlap the title, even with a narrow sidebar or increased UI scale.
    bl_label = ""

    def draw_header(self, context):
        width = context.region.width / max(context.preferences.system.ui_scale, 0.1)
        title = ("Dataref Animation Controller" if width >= 285 else
                 "Dataref Controller" if width >= 215 else "Datarefs")
        self.layout.label(text=title + " (Beta)")

    def draw(self, context):
        layout = self.layout
        layout.use_property_decorate = False
        groups = _groups(context.scene)
        if not groups:
            layout.label(text="No animated rig in this scene.")
            return
        sid = str(context.scene.as_pointer())
        rows = defaultdict(dict)
        for row in context.window_manager.xplane_obj_sliders:
            if row.scene_id == sid:
                rows[row.group][row.path] = row
        # Group deep namespaces by their first two components. Preserve
        # the exact path (including array indices) as the control identity.
        sections = defaultdict(list)
        for group in sorted(groups):
            sections["/".join(group.split("/")[:2])].append(group)

        def toggle(parent, title, group, expanded):
            button = parent.operator("xplane_obj.preview_group", text=title,
                                     emboss=False, icon="TRIA_DOWN" if expanded else "TRIA_RIGHT")
            button.section = False
            button.refresh = False
            button.group = group
            return button

        for prefix, children in sorted(sections.items()):
            box = layout.box()
            nested = len(children) > 1
            if nested:
                opened = (sid, prefix) in _sections
                toggle(box, prefix, prefix, opened).section = True
                if not opened:
                    continue
            for group in children:
                key = (sid, group)
                expanded = key in _open and rows[group].keys() == groups[group].keys()
                title = group[len(prefix)+1:] if nested and group != prefix else group
                toggle(box, title, group, expanded).refresh = key in _open and not expanded
                if expanded:
                    for path, row in rows[group].items():
                        col = box.column(align=True)
                        col.label(text=path.rsplit("/", 1)[-1])
                        col.prop(row, "position", text="", slider=True)
        layout.operator("xplane_obj.preview_reset")


_CLASSES = (XPLANE_PG_preview_slider, XPLANE_OT_preview_group,
            XPLANE_OT_preview_reset, XPLANE_PT_dataref_controller)
_handlers = bpy.app.handlers
_HOOKS = ((_handlers.frame_change_pre, _restore), (_handlers.save_pre, _restore),
          (_handlers.load_pre, _forget), (_handlers.undo_pre, _forget),
          (_handlers.redo_pre, _forget), (_handlers.depsgraph_update_post, _invalidate))


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.xplane_obj_sliders = CollectionProperty(
        type=XPLANE_PG_preview_slider, options={"SKIP_SAVE"})
    for handlers, fn in _HOOKS:
        handlers.append(fn)


def unregister():
    _forget()
    for handlers, fn in _HOOKS:
        if fn in handlers:
            handlers.remove(fn)
    del bpy.types.WindowManager.xplane_obj_sliders
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

