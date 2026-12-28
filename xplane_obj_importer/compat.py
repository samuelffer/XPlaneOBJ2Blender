"""Version-compatibility shims for Blender 3.6-4.5 (single source tree).

One place for every version decision in the importer, so later ports do not
scatter ``bpy.app.version`` / ``hasattr`` checks through the code.  Flags are
computed once at import; helpers hide the API differences behind one call.

Measured against the real binaries (see reports/IMPLEMENTATION.md):
  * ``use_auto_smooth`` exists on mesh *instances* in 3.6/4.0 and is gone
    in 4.1+; ``hasattr(bpy.types.Mesh, ...)`` is False even where the
    property exists, so the flag is version-based and the helper below
    still guards on the instance.
  * Slotted Actions exist only in 4.4+; the legacy ``action.fcurves``
    proxy creates an unbound "Legacy Slot" there (the rig does not
    animate) unless a slot is created and assigned first.
  * ``ShaderNodeMix`` socket *indices* differ from the old
    ``ShaderNodeMixRGB`` (it exposes one socket set per data type) and
    name lookup resolves to the FLOAT socket on 3.6, so sockets are
    found by identifier, with the measured index as fallback.
  * Default Point/Spot light energy is 10.0 in every version 3.6-4.5.
"""

import bpy

VERSION = bpy.app.version

#: Blender 4.2+ (EEVEE Next, ``surface_render_method``, Extension packages).
IS_42_PLUS = VERSION >= (4, 2, 0)

#: Blender 4.4+ (slotted Actions: layers/strips/channelbags/slots).
HAS_SLOTTED_ACTIONS = VERSION >= (4, 4, 0)

#: ``Mesh.use_auto_smooth`` exists up to 4.0; removed in 4.1.
HAS_AUTO_SMOOTH = VERSION < (4, 1, 0)


# ---------------------------------------------------------------------------
# Custom split normals (B3)
# ---------------------------------------------------------------------------

def set_custom_normals(mesh, normals):
    """Apply split normals, enabling auto-smooth where it still exists.

    On Blender 3.6/4.0 ``normals_split_custom_set`` is ignored by
    ``calc_normals_split`` (and therefore by the XP2B exporter) unless
    ``use_auto_smooth`` is on; the property was removed in 4.1, so the
    guard is per-instance ``hasattr`` and costs nothing there.
    """
    mesh.normals_split_custom_set(normals)
    if hasattr(mesh, "use_auto_smooth"):
        mesh.use_auto_smooth = True


# ---------------------------------------------------------------------------
# Actions (B1)
# ---------------------------------------------------------------------------

def _channelbag(action, slot):
    """Channelbag of ``slot`` in ``action``, creating layer/strip as needed."""
    layer = action.layers[0] if len(action.layers) else action.layers.new("Layer")
    strip = None
    for candidate in layer.strips:
        if candidate.type == "KEYFRAME":
            strip = candidate
            break
    if strip is None:
        strip = layer.strips.new(type="KEYFRAME")
    return strip.channelbag(slot, ensure=True)


def new_action(obj, action_name, channels):
    """Create an Action with LINEAR F-curves, bound to ``obj``.

    ``channels`` is a list of ``(data_path, index, [(frame, value), ...])``.

    On Blender < 4.4 the legacy ``action.fcurves`` API is used as before.
    On 4.4+ a slot is created explicitly and assigned to
    ``obj.animation_data.action_slot`` *before* any F-curve is written,
    and the curves are written through the slot's channelbag (with the
    group assigned on the channelbag).  Without the bound slot the
    legacy proxy creates an unbound "Legacy Slot": the keys exist but
    the object does not animate and the XP2B exporter sees no rig.
    If the channelbag path fails for any reason, fall back to the legacy
    proxy with the slot already bound, which the proxy then reuses.
    """
    action = bpy.data.actions.new(action_name)
    if obj.animation_data is None:
        obj.animation_data_create()
    obj.animation_data.action = action

    group = None
    fcurve_source = action.fcurves
    if HAS_SLOTTED_ACTIONS:
        try:
            slot = action.slots.new(id_type="OBJECT", name=obj.name)
            obj.animation_data.action_slot = slot
            channelbag = _channelbag(action, slot)
            fcurve_source = channelbag.fcurves
            group = channelbag.groups.new(obj.name)
        except Exception:
            # Slot already bound above: the legacy proxy writes into it.
            fcurve_source = action.fcurves
            group = None

    for data_path, index, points in channels:
        if group is not None:
            fcurve = fcurve_source.new(data_path=data_path, index=index)
            fcurve.group = group
        else:
            fcurve = fcurve_source.new(
                data_path=data_path, index=index, action_group=obj.name)
        fcurve.keyframe_points.add(len(points))
        for keyframe_point, (frame, value) in zip(fcurve.keyframe_points, points):
            keyframe_point.co = (float(frame), float(value))
            keyframe_point.interpolation = "LINEAR"
        fcurve.update()
    return action


# ---------------------------------------------------------------------------
# Shader nodes (A1)
# ---------------------------------------------------------------------------

def _socket(sockets, identifier, fallback_index):
    for sock in sockets:
        if sock.identifier == identifier:
            return sock
    return sockets[fallback_index]


def new_mix_rgb(nodes):
    """``ShaderNodeMix`` configured as the old ``ShaderNodeMixRGB``.

    Returns ``(node, factor, a, b, result)`` for the RGBA sockets.
    ``ShaderNodeMixRGB`` is deprecated since 4.0 (still present in 4.5,
    but legacy); ``ShaderNodeMix`` exists since 3.4 with the same
    multiply behaviour once ``data_type`` is ``"RGBA"``.
    """
    node = nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.blend_type = "MULTIPLY"
    factor = _socket(node.inputs, "Factor_Float", 0)
    a = _socket(node.inputs, "A_Color", 6)
    b = _socket(node.inputs, "B_Color", 7)
    result = _socket(node.outputs, "Result_Color", 2)
    return node, factor, a, b, result
