"""Bundled, structurally guarded, in-memory patch for XPlane2Blender.

0.12.0 (DESIGN-0.12 §2.5/§6): XPlane2Blender 4.5.0 has no line support
(no VLINE writer, LINES is never emitted, POINT_COUNTS hardcodes lines
to 0) and no writers for ``RAIN_friction``, the 1200-form
``THERMAL_source`` or ``LOAD_CENTER``.  This module monkey-patches
those six hook points IN MEMORY ONLY — the user's separate
XPlane2Blender install is never touched, no file is written there.

Rules (DESIGN-0.12 §0.5):

1. Structural guard: patch only when the installed XPlane2Blender
   exposes every hook point with a compatible shape (functions
   present, signatures callable with the arguments the patch passes)
   — verified at registration time.  Any mismatch -> warn once,
   patch nothing (LINES / LOAD_CENTER / RAIN_friction /
   THERMAL_source do not export; the import still works and the
   import report says so).  The version number is only reported,
   never a gate: 4.4.0 and 4.5.0 are both covered (the seven bone
   functions the patch touches are byte-identical between them).
   A future version applies only while its structure still matches;
   otherwise it is refused safely.
2. Idempotent: a module-level ``_patched`` flag; patching twice is a
   no-op.
3. Never break export: every wrapped method calls the original inside
   try/except; on any exception it logs ``logger.error`` and falls back
   to the original behaviour (lines silently dropped, exactly as
   unpatched 4.5.0).
4. No file writes to the XPlane2Blender install: only in-memory
   function objects are touched.
5. Upstream in parallel: the same patch is filed as an XPlane2Blender
   issue/PR; if upstream ships it, the structural guard in rule 1
   lets a later version with the same hook shapes keep working, and
   a version that changes the hooks is refused instead of mis-patched.

The importer marks line meshes with ``obj["xplane_line_mesh"] = True``
and a ``xplane_line_color`` color attribute; the patch keys off that
marker — never off "has edges but no faces", which would misfire on a
genuinely empty mesh.  The three header lines are read from the export
root object's custom properties (``xplane_rain_friction``,
``xplane_thermal_source`` as JSON, ``xplane_load_center``), which the
importer sets; the patch writes them as header attributes, never as
mesh-section custom attributes (DESIGN-0.12 §0.4).

0.12.1 (DESIGN-0.12.1 §B, Fix B): XPlane2Blender discards a root
object's own transform by design — ``XPlaneBone.getBakeMatrixForAttached``
returns Identity for a root (its comment: the root "is its own
coordinate system"), so moving the root in Blender never reaches the
export: the mesh vertices stay at the old place and the animation
keyframes stay at the old coordinates.  Hooks P7–P8 fix that for the
OBJECT-root case with the exporter's own static mechanism
(``_writeStaticTranslation`` / ``_writeStaticRotation``, the static
forms of ``ANIM_trans`` / ``ANIM_rotate``): a root whose world
transform is not identity gets a static ``ANIM_begin`` … ``ANIM_end``
block at the start of its command range, which places its vertices
and its descendants' keyframes once.  The placement is measured from
the root's own world matrix — never guessed.

The COLLECTION-root case needs no patch, and gets none: stock
XPlane2Blender already expresses the placement there — a top-level
mesh's vertices are baked with its world matrix, and an animated
descendant's own static translation carries the placement (its
pre-animation matrix is in world coordinates, because the synthetic
root's post-animation matrix is Identity).  Measured on the moved
GNS, stock collection export already lands the button keys exactly
on the Stinson positions (nav (-0.0720, -0.1112, 1.5581), cursor
(0.0724, -0.1112, 1.5581)); emitting a root static ANIM there as well
would place the animated descendants TWICE.  The earlier reading of
the collection case as "keys wrong" mistook the file key values
(C172-relative by design, inside the button's own static ANIM) for
effective positions.  See VERIFY-0.12.1.md for the numbers.

0.12.2 (DESIGN-0.12.2): the 0.12.1 exact-version guard
(``PATCH_XP2B_VERSION = (4, 5, 0)``) refused the whole patch on the
user's XPlane2Blender 4.4.0, so Fix B never ran on his machine —
even though every function the patch touches is byte-identical
between 4.4.0 and 4.5.0.  The exact guard is replaced by the
structural guard in rule 1 above.  Nothing else changes: same
hooks P1–P8, same epsilon, same root rules.

A root at identity (within epsilon) emits nothing, so an untouched
scene exports byte-identical.  A non-unit scale is never patched (a
static ANIM cannot express scale): warn once and leave the original
behaviour.  The legacy VLIGHT table keeps stock behaviour (it reads
the light's local ``location`` directly, never the bake); see
VERIFY-0.12.1.md for the measured light positions.
"""

import inspect
import json
import math

# Hook points the patch relies on, as (class, method, positional
# arguments the patch passes, counting ``self``).  The guard is
# structural, not a version number (DESIGN-0.12.2): XPlane2Blender
# 4.4.0 and 4.5.0 both satisfy it — the seven bone functions below
# are byte-identical between them — and a future version applies
# only while its hook shapes still match.  The list is built inside
# ensure_patched(), after the XP2B classes are imported.

_patched = False
_patch_state = "not attempted"


def patch_state() -> str:
    """One-line status for the import report ("applied (XPlane2Blender 4.5.0, ...)", ...)."""
    return _patch_state


def is_patched() -> bool:
    return _patched


def _hook_points_ok(hook_points):
    """Check every hook point exists and accepts the patched call.

    ``hook_points`` is an iterable of (class, method name, positional
    argument count including ``self``).  Returns None when all match,
    else a short reason naming the first mismatch.  A signature that
    takes more positional arguments is still compatible when the
    extras are optional (or ``*args``); a signature that requires
    more than the patch passes, or takes fewer, is a refusal.
    """
    for cls, name, nargs in hook_points:
        func = getattr(cls, name, None)
        if not callable(func):
            return f"{cls.__name__}.{name} is missing"
        try:
            params = list(inspect.signature(func).parameters.values())
        except (TypeError, ValueError):
            continue  # cannot introspect: presence is the check
        positional = [p for p in params
                      if p.kind in (p.POSITIONAL_ONLY,
                                    p.POSITIONAL_OR_KEYWORD)]
        required = sum(1 for p in positional
                       if p.default is inspect.Parameter.empty)
        has_varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
        if required > nargs:
            return (f"{cls.__name__}.{name} requires "
                    f"{required} positional arguments")
        if len(positional) < nargs and not has_varargs:
            return (f"{cls.__name__}.{name} takes only "
                    f"{len(positional)} positional arguments")
    return None


def ensure_patched() -> bool:
    """Apply the patch when the registered XPlane2Blender exposes the
    expected hook points (structural guard, DESIGN-0.12.2).

    Returns True when the patch is active (or was already active).
    Never raises: any failure leaves the original behaviour in place
    and records the reason in :func:`patch_state`.
    """
    global _patched, _patch_state
    if _patched:
        return True
    try:
        import io_xplane2blender as xp
    except Exception:
        _patch_state = "unavailable: XPlane2Blender is not registered"
        return False
    try:
        version = tuple(xp.bl_info.get("version", (0, 0, 0)))
    except Exception:
        version = (0, 0, 0)
    # The version is reported only, never a gate (DESIGN-0.12.2).
    version_str = ".".join(str(v) for v in version)
    try:
        from io_xplane2blender.xplane_helpers import floatToStr, logger
        from io_xplane2blender.xplane_types import (
            xplane_bone,
            xplane_header,
            xplane_mesh,
            xplane_primitive,
        )
        from io_xplane2blender.xplane_types.xplane_attribute import (
            XPlaneAttribute,
        )
    except Exception as exc:  # noqa: BLE001 - import layout differs
        _patch_state = (
            f"skipped: could not import XPlane2Blender internals ({exc}) "
            f"[XP2B {version_str}]"
        )
        return False

    # The hook points must exist with a compatible shape; anything
    # else is a refusal, not a guess.  This covers the seven bone
    # functions the patch touches (getBakeMatrixForAttached,
    # writeAnimationPrefix, writeAnimationSuffix,
    # _writeStaticTranslation, _writeStaticRotation,
    # getFirstAnimatedParent, getBlenderWorldMatrix) plus the five
    # methods the patch wraps.
    hook_points = (
        (xplane_mesh.XPlaneMesh, "__init__", 1),
        (xplane_mesh.XPlaneMesh, "collectXPlaneObjects", 2),
        (xplane_mesh.XPlaneMesh, "writeVertices", 1),
        (xplane_primitive.XPlanePrimitive, "write", 1),
        (xplane_header.XPlaneHeader, "_init", 1),
        (xplane_bone.XPlaneBone, "writeAnimationPrefix", 1),
        (xplane_bone.XPlaneBone, "writeAnimationSuffix", 1),
        (xplane_bone.XPlaneBone, "_writeStaticTranslation", 2),
        (xplane_bone.XPlaneBone, "_writeStaticRotation", 2),
        (xplane_bone.XPlaneBone, "getBakeMatrixForAttached", 1),
        (xplane_bone.XPlaneBone, "getFirstAnimatedParent", 1),
        (xplane_bone.XPlaneBone, "getBlenderWorldMatrix", 1),
    )
    reason = _hook_points_ok(hook_points)
    if reason is not None:
        _patch_state = (
            "skipped: XPlane2Blender "
            f"{version_str} internals do not match the expected hook "
            f"points ({reason}); patch not applied (LINES / LOAD_CENTER / "
            "RAIN_friction / THERMAL_source will not export)"
        )
        return False

    _orig_mesh_init = xplane_mesh.XPlaneMesh.__init__
    _orig_collect = xplane_mesh.XPlaneMesh.collectXPlaneObjects
    _orig_write_vertices = xplane_mesh.XPlaneMesh.writeVertices
    _orig_prim_write = xplane_primitive.XPlanePrimitive.write
    _orig_header_init = xplane_header.XPlaneHeader._init
    _orig_prefix = xplane_bone.XPlaneBone.writeAnimationPrefix
    _orig_suffix = xplane_bone.XPlaneBone.writeAnimationSuffix

    # P1 — XPlaneMesh.__init__: line tables (DESIGN-0.12 §6 P1).
    def _mesh_init(self):
        _orig_mesh_init(self)
        # VLINE table (X-space position + RGB).  The line entries go
        # into the SHARED index table (self.indices, the same table
        # TRIS reads) — NOT into a separate table.
        self.line_vertices = []
        self.line_globalindex = 0

    # P2 — collectXPlaneObjects second pass: line meshes (DESIGN-0.12 §6 P2).
    def _collect(self, xplaneObjects):
        _orig_collect(self, xplaneObjects)
        try:
            import bpy
            dg = bpy.context.evaluated_depsgraph_get()
            optimize = bool(bpy.context.scene.xplane.optimize)
            for xplaneObject in xplaneObjects:
                # Every mesh object gets a line range (default empty)
                # so XPlanePrimitive.write can read it unconditionally.
                xplaneObject.line_indices = [0, 0]
                bl_obj = getattr(xplaneObject, "blenderObject", None)
                if (bl_obj is None or xplaneObject.type != "MESH"
                        or not bl_obj.get("xplane_line_mesh")):
                    continue
                if not getattr(xplaneObject, "xplaneBone", None):
                    continue
                evaluated_obj = bl_obj.evaluated_get(dg)
                try:
                    mesh = evaluated_obj.to_mesh(
                        preserve_all_data_layers=True, depsgraph=dg)
                except Exception:
                    continue
                try:
                    mesh.transform(xplaneObject.bakeMatrix)
                    colors = None
                    try:
                        attr = None
                        try:
                            attr = mesh.color_attributes.get(
                                "xplane_line_color")
                        except Exception:
                            attr = None
                        if attr is None:
                            try:
                                attr = mesh.attributes["xplane_line_color"]
                            except Exception:
                                attr = None
                        if attr is not None:
                            colors = [tuple(c.color)[:3]
                                      for c in attr.data]
                    except Exception:
                        colors = None
                    start = len(self.indices)
                    seen = {}
                    for edge in mesh.edges:
                        for vert_index in edge.vertices:
                            vert = mesh.vertices[vert_index]
                            pos = _vec_b_to_x(vert.co)
                            rgb = (colors[vert_index] if colors is not None
                                   and vert_index < len(colors)
                                   else (1.0, 1.0, 1.0))
                            key = (pos, rgb)
                            if optimize:
                                line_index = seen.get(key, -1)
                            else:
                                line_index = -1
                            if line_index == -1:
                                line_index = self.line_globalindex
                                self.line_vertices.append(
                                    (pos[0], pos[1], pos[2],
                                     rgb[0], rgb[1], rgb[2]))
                                self.line_globalindex += 1
                                if optimize:
                                    seen[key] = line_index
                            self.indices.append(line_index)
                    xplaneObject.line_indices = [start, len(self.indices)]
                finally:
                    evaluated_obj.to_mesh_clear()
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: line collection failed, lines dropped "
                f"(unpatched 4.5.0 behaviour): {exc}")

    # P3 — writeVertices: VLINE rows after the VT rows (DESIGN-0.12 §6 P3).
    # Data-record order is free per the spec, so appending after VT is legal.
    def _write_vertices(self):
        out = _orig_write_vertices(self)
        try:
            if getattr(self, "line_vertices", None):
                out += "".join(
                    "VLINE\t%s\n" % "\t".join(
                        floatToStr(component) for component in line)
                    for line in self.line_vertices
                )
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: VLINE write failed, lines dropped "
                f"(unpatched 4.5.0 behaviour): {exc}")
        return out

    # P4 — XPlanePrimitive.write: material block + LINES (DESIGN-0.12 §6 P4).
    def _prim_write(self):
        out = _orig_prim_write(self)
        try:
            line_range = getattr(self, "line_indices", [0, 0])
            if not line_range or line_range[1] <= line_range[0]:
                return out
            # A line-only mesh got no material block from the original
            # (its TRIS gate is closed); emit it once here, before the
            # LINES command.  A mesh with triangles already emitted it.
            if not (self.indices[1] > self.indices[0]):
                out += self.material.write()
            indent = self.xplaneBone.getIndent()
            out += "%sLINES\t%d %d\n" % (
                indent, line_range[0], line_range[1] - line_range[0])
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: LINES write failed, lines dropped "
                f"(unpatched 4.5.0 behaviour): {exc}")
        return out

    # P5/P6 — XPlaneHeader._init: POINT_COUNTS lines + the three header
    # lines XP2B cannot write (DESIGN-0.12 §6 P5/P6).  _init runs from
    # write(), after mesh collection, so line data already exists.
    def _header_init(self):
        _orig_header_init(self)
        try:
            mesh = self.xplaneFile.mesh
            point_counts = self.attributes.get("POINT_COUNTS")
            if point_counts is not None:
                value = point_counts.getValue(0)
                if isinstance(value, (list, tuple)) and len(value) == 4:
                    point_counts.setValue((
                        value[0],
                        len(getattr(mesh, "line_vertices", [])),
                        value[2],
                        len(mesh.indices),
                    ))
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: POINT_COUNTS fix failed "
                f"(unpatched 4.5.0 behaviour): {exc}")
        try:
            import bpy
            root = None
            try:
                root = self.xplaneFile.rootBone.blenderObject
            except Exception:
                root = None
            if root is None:
                return
            version = int(bpy.context.scene.xplane.version)
            rain_friction = root.get("xplane_rain_friction", "")
            if rain_friction and version >= 1210:
                attr = XPlaneAttribute("RAIN_friction", None)
                attr.setValue(str(rain_friction))
                self.attributes.add(attr)
            thermal_raw = root.get("xplane_thermal_source", "")
            if thermal_raw and version >= 1200:
                try:
                    sources = json.loads(str(thermal_raw))
                except Exception:
                    sources = []
                if sources:
                    attr = XPlaneAttribute("THERMAL_source", None)
                    attr.removeValues()
                    for temp_dataref, toggle_dataref in sources:
                        attr.addValue(
                            f"{temp_dataref} {toggle_dataref}")
                    self.attributes.add(attr)
            load_center = root.get("xplane_load_center", "")
            if load_center and version >= 1210:
                attr = XPlaneAttribute("LOAD_CENTER", None)
                attr.setValue(str(load_center))
                self.attributes.add(attr)
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: header lines failed, lines dropped "
                f"(unpatched 4.5.0 behaviour): {exc}")

    # P7–P8 — root placement (DESIGN-0.12.1 §B, Fix B).
    #
    # A placement bone is an OBJECT root only (parent None, has a
    # Blender object): the one root whose transform XP2B discards.
    # A direct child of the synthetic collection root is NOT a
    # placement bone — stock XP2B already expresses its placement
    # (vertices baked with the world matrix, animated descendants
    # carrying it in their own static translations), so patching it
    # would place its subtree twice.  The placement is the root's
    # world matrix, measured here — never guessed.
    #
    # Epsilons: a translation below 1e-4 m or a rotation below 1e-3 deg
    # emits nothing (safely above the writers' rounding — translation
    # rounds to 5 decimals, rotation to PRECISION_KEYFRAME=5 decimals
    # of degrees — so an untouched scene exports byte-identical).
    # A non-unit scale is never patched: a static ANIM cannot express
    # scale, so warn once and keep the original behaviour.
    _warned_placements = set()

    def _placement_for_static_anim(bone):
        """World matrix of ``bone`` when it needs a static ANIM, else None.

        None means: not a placement bone, not animated-free (an
        animated root keeps its original keyframed prefix), identity
        within epsilon, or non-unit scale.  P7 and P8 both call this
        one helper, so the prefix and the suffix can never disagree
        with each other — a static ANIM_begin without its ANIM_end
        (or the reverse) is ruled out by construction.
        """
        try:
            if bone.isAnimated():
                return None
            xo = getattr(bone, "xplaneObject", None)
            if xo is not None and len(getattr(xo, "animAttributes", [])) > 0:
                return None
            bo = getattr(bone, "blenderObject", None)
            if bo is None:
                return None
            # Object root only.  A collection child is deliberately
            # excluded (see the module docstring): stock XP2B already
            # places it, and a static ANIM here would double-place
            # its animated descendants.
            if getattr(bone, "parent", None) is not None:
                return None
            matrix = bo.matrix_world.copy()
            loc, rot, scale = matrix.decompose()
            trans_small = (abs(loc.x) < 1e-4 and abs(loc.y) < 1e-4
                           and abs(loc.z) < 1e-4)
            euler = rot.to_euler("XYZ")
            rot_small = all(abs(math.degrees(a)) < 1e-3 for a in euler)
            if trans_small and rot_small:
                return None
            if (abs(scale.x - 1.0) > 1e-4 or abs(scale.y - 1.0) > 1e-4
                    or abs(scale.z - 1.0) > 1e-4):
                key = ("scale", getattr(bo, "name", "?"))
                if key not in _warned_placements:
                    _warned_placements.add(key)
                    logger.warning(
                        "xplane_patch_xp2b: root '%s' has non-unit scale "
                        "(%s); the root-placement fix is skipped for it "
                        "(a static ANIM cannot express scale)" % (
                            getattr(bo, "name", "?"),
                            tuple(round(s, 4) for s in scale)))
                return None
            return matrix
        except Exception:
            return None

    # P7 — writeAnimationPrefix: emit the static displacement for a
    # placement bone whose original prefix is empty (not animated, no
    # anim attributes).  The original is called first and kept verbatim
    # (a debug comment, when enabled, stays in place); the static ANIM
    # is appended after it.
    def _prefix(self):
        orig = _orig_prefix(self)
        try:
            placement = _placement_for_static_anim(self)
            if placement is None:
                return orig
            indent = self.getIndent()
            out = orig + indent + "ANIM_begin\n"
            out += self._writeStaticTranslation(placement)
            out += self._writeStaticRotation(placement)
            return out
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: root-placement prefix failed, "
                f"original prefix kept: {exc}")
            return orig

    # P8 — writeAnimationSuffix: close the ANIM block P7 opened.  Same
    # condition, same helper, so a prefix without its suffix (or the
    # reverse) cannot happen.
    def _suffix(self):
        orig = _orig_suffix(self)
        try:
            placement = _placement_for_static_anim(self)
            if placement is None:
                return orig
            return orig + f"{self.getIndent()}ANIM_end\n"
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: root-placement suffix failed, "
                f"original suffix kept: {exc}")
            return orig

    xplane_mesh.XPlaneMesh.__init__ = _mesh_init
    xplane_mesh.XPlaneMesh.collectXPlaneObjects = _collect
    xplane_mesh.XPlaneMesh.writeVertices = _write_vertices
    xplane_primitive.XPlanePrimitive.write = _prim_write
    xplane_header.XPlaneHeader._init = _header_init
    xplane_bone.XPlaneBone.writeAnimationPrefix = _prefix
    xplane_bone.XPlaneBone.writeAnimationSuffix = _suffix

    _patched = True
    _patch_state = (f"applied (XPlane2Blender {version_str}, "
                    "incl. root placement)")
    return True


def _vec_b_to_x(vec):
    """Blender (x, y, z) -> X-Plane (x, z, -y), as XP2B's vec_b_to_x."""
    return (vec[0], vec[2], -vec[1])
