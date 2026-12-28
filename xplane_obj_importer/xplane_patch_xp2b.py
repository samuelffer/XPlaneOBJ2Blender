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

0.13.0 (REGRESSION-0.13 F2): a root placed by .acf import carries its
slot offset in the ``xplane_acf_prt_ref`` custom property (feet /
degrees, as written) — and Fix B was baking that placement offset
into the export as a static ANIM block.  Placement is display-only by
design (0.8.1: exports with/without placement are byte-identical),
and baking it would double-apply it when the OBJ is re-attached at
the same slot (the double-offset trap).  The bug went unnoticed
because all 7 Laminar .acfs have zero offsets; it only manifests with
non-zero offsets (H145: (0, -0.79, -3.81) ft).  P7–P8 now subtract the
tagged placement offset from the root transform first, so a root
sitting exactly at its placement emits nothing, while a further user
move still exports its residual.  Untagged roots are unaffected.

0.13.0 (Finding F1): stock XPlane2Blender drops ALL animations on a
second direct-API export in one session — ``xplane_file`` keeps a
module-level ``_all_keyframe_infos`` cache, keyed by scene name,
cleared only by the plural ``createFilesFromBlenderRootObjects``
(the export operator's path).  Optional hook P9 wraps the singular
``createFileFromBlenderRootObject`` so it clears the cache before
delegating (the same ``.clear()`` the plural path already does).
P9 is optional: a missing cache or singular function, or an
incompatible shape, skips ONLY P9 (logged in the state) and never
refuses the rest of the patch.  The clear is skipped when P9 is
called from the plural function itself, which clears the cache at
the end of its own run — clearing per root would rescan the
keyframes once per root.

0.14.0 (C3): XPlane2Blender's ``device_lighting_channel`` IntProperty
has ``min=0``, so an ``ATTR_cockpit_device`` lighting channel of -1
("no rheostat", real XP12 files: sf50/G1000_screens.obj PFD1/MFD)
clamps to 0 on assignment and the re-export loses it.  Hook P10 wraps
``XPlaneMaterial.collectCockpitAttributes`` and restores the true
channel — stored by the importer on the material as the
``xplane_device_lighting_channel`` custom property — into the
ATTR_cockpit_device value after the original collection.  Only
materials carrying that property are touched; everything else keeps
stock behaviour exactly.

0.14.0 (C2): XPlane2Blender never writes ``ATTR_hud_reset``.
``XPlaneCommands.writeReseters`` is supposed to reset a setter the
next object does not carry, but its WHITE_LIST hack adds every known
directive to the incoming set, so the "not carried" test never fires
— the reseter path is dead code for every white-listed attribute.
Once a mesh writes ``ATTR_hud_glass``, every following mesh inherits
HUD-glass state in the re-export (F-14D_glass_pilot.obj: 12 real HUD
triangles became 197).  Hook P11 wraps ``writeReseters`` and emits
``ATTR_hud_reset`` before a non-HUD object while HUD state is
currently effective, updating the written-state map exactly as the
original would have.  Only the HUD pair is repaired — the same
defect exists for the other white-listed setters, but their leakage
is not visible in the roundtrip gate and is left alone.

0.14.0 (C6): XPlane2Blender writes ``ATTR_manip_noop`` with no
parameters (its collect builds ``value = ()``), dropping the file's
cursor — the SF50 cockpit writes ``ATTR_manip_noop none`` four
times.  Hook P12 wraps ``XPlaneManipulator.collect`` and, for a noop
manipulator whose Blender object carries the importer's
``xplane_manip_noop_cursor`` property, restores the cursor into the
collected attribute value.  Objects without the property (including
a bare source noop) keep stock behaviour exactly.

0.14.1 (Fix A, hook P13): X-Plane 12 photometric LIGHT_PARAM
intensities carry a candela suffix (``765000cd``), which
XPlane2Blender's ``XPlaneLight.collect`` rejects: for a known param
light it runs ``float()`` over every parameter token
(``xplane_light.py``, the known-def branch) and logs an error that
cancels the WHOLE export (0 bytes).  The automatic-light path is no
escape — it rebuilds every parameter from Blender light properties
(colour, size, spot cone) and cannot reproduce the file's tokens
byte-identically.  So the importer keeps the ``Ncd`` token verbatim
in the light's ``xplane.params`` string (``XPlaneLight.write`` emits
it verbatim), and P13 wraps ``XPlaneLight.collect`` so that, only
for a light the importer tagged with the
``xplane_light_photometric_cd`` custom property, the suffix is
stripped from the Blender params string for the duration of the
original ``collect()`` and restored in a ``finally`` — the
``self.params`` string ``__init__`` captured already holds the
``cd`` token, so ``write()`` emits it.  Only the ``cd`` suffix of
numeric tokens is touched (same regex as the parser); every other
token, and every untagged light, keeps stock behaviour exactly.
P13 is OPTIONAL like P9: if ``XPlaneLight.collect`` is missing or
has an incompatible shape, ONLY P13 is skipped and the importer
falls back to the 0.14.0 behaviour (strip the suffix at import, so
the export still succeeds without the unit) instead of failing.

0.14.2 (spill-alpha exact, hook P14): ``LIGHT_CUSTOM`` /
``LIGHT_SPILL_CUSTOM`` carry an alpha in slot 4 that stock
XPlane2Blender cannot reproduce — the custom write emits the
Blender light energy (default 10) in that slot, and the spill
params dataclass hardcodes ``a = 1``.  The importer folds the
alpha into the preview colour (visually exact, lights are
additive) but keeps the original R G B A tokens on the object, and
P14 wraps ``XPlaneLight.write`` so that, only for a light the
importer tagged with the ``xplane_light_spill_alpha_exact`` custom
property, those four tokens are substituted back into the emitted
line — position, size, direction, width and dataref keep stock
values.  P14 is OPTIONAL like P9/P13: if ``XPlaneLight.write`` is
missing or has an incompatible shape, ONLY P14 is skipped and the
importer falls back to the 0.14.1 behaviour (folded RGB, alpha 1 /
default energy) instead of failing.

0.14.2 (hook P15): GLOBAL_specular is LOST on re-export for whole
material classes, even though the HUD quad itself roundtrips fine
(``GLOBAL_specular 1`` becomes ``ATTR_shiny_rat 1`` — an equivalent
rewrite, since the spec defines both as the same specular level, one
file-global, one per-batch).  Measured 2026-12-27 (Blender 4.1.1 +
XP2B 4.4.0-rc-1): stock XP2B writes ``ATTR_shiny_rat`` only for
non-cockpit, non-metalness materials (``xplane_material.py``
``collect()``), writes ``GLOBAL_specular 1`` in the header only for
metalness files whose export type yields a valid reference material
(``xplane_header.py:921-930``), and writes no specular line at all
for cockpit (panel/device/lit_only) materials.  So a cockpit batch
at 0.5 exports at 0.0 (synthetic S9/S10/S11; real: SF50
``CirrusSF50_cockpit.obj`` panel 0.85, F-14 ``F-14D_cockpit.obj``
lit_only 1.0 on 414 drawn triangles, SF50 ``G1000_screens.obj``
device 0.85 on 16 triangles), a metalness file exported as cockpit
type loses it entirely (F-14 cockpit: all 4126 triangles 1.0 -> 0.0,
because no collected material passes ``validateCockpit`` with draw
on, so ``referenceMaterials[0]`` is None), and a per-batch
``ATTR_shiny_rat`` override inside a metalness file is flattened to
the header 1.0 (``cockpit_panel_G1000.obj``: 804 triangles 0.2 ->
1.0).  P15 wraps ``XPlaneMaterial.collect`` and, after the original
runs, sets ``ATTR_shiny_rat`` to the material's
``specular_intensity`` — the effective level the importer computed
from ``ATTR_shiny_rat`` / ``GLOBAL_specular`` — but ONLY for a
material the importer marked with the
``xplane_obj_importer_specular`` custom property, ONLY when stock
XP2B left the attribute unset, and ONLY when the material draws.
A metalness material at level 1.0 is a no-op in practice: the header
already wrote ``GLOBAL_specular 1`` and the writer's
``canWriteAttribute`` drops the identical per-material line.  P15 is
OPTIONAL like P9/P13: a missing ``XPlaneMaterial.collect`` or an
incompatible shape skips ONLY P15 and never refuses the patch.

0.14.1 (FIX-B, P10 extension): stock XPlane2Blender declares
``ATTR_cockpit_hud`` in the material's cockpit attributes but no code
path ever sets it, so a file carrying it (the F-14's legacy HUD quad,
``F-14D_hud_image.obj``) loses it on re-export.  This extends the
P10 ``collectCockpitAttributes`` wrapper: a material carrying the
importer's ``xplane_cockpit_hud`` custom property gets the attribute
restored.  Only such materials are touched.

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
import re

# 0.14.1 (Fix A, P13): the XP12 photometric "cd" suffix, same shape
# as the parser's _PHOTOMETRIC_CD_RE — a numeric token with a trailing
# "cd" (``765000cd``).  Non-numeric tokens (datarefs) never match.
_PHOTOMETRIC_CD_RE = re.compile(
    r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)cd$")


def _strip_cd_token(token: str) -> str:
    """Strip a trailing ``cd`` unit from one numeric token, else verbatim."""
    match = _PHOTOMETRIC_CD_RE.match(token)
    return match.group(1) if match is not None else token

# Hook points the patch relies on, as (class, method, positional
# arguments the patch passes, counting ``self``).  The guard is
# structural, not a version number (DESIGN-0.12.2): XPlane2Blender
# 4.4.0 and 4.5.0 both satisfy it — the seven bone functions below
# are byte-identical between them — and a future version applies
# only while its hook shapes still match.  The list is built inside
# ensure_patched(), after the XP2B classes are imported.

_patched = False
_patch_state = "not attempted"

# Optional hook P9 (0.13.0, Finding F1) — see _install_f1_keyframe_hook.
_f1_hook_state = "not attempted"

# Optional hook P13 (0.14.1, Fix A) — see _install_photometric_cd_hook.
_photometric_hook_state = "not attempted"

# Optional hook P14 (0.14.2, spill-alpha exact) — see
# _install_spill_alpha_hook.
_spill_alpha_hook_state = "not attempted"

# Optional hook P15 (0.14.2) — see _install_specular_hook.
_specular_hook_state = "not attempted"

# 0.14.2 (P14): a LIGHT_CUSTOM / LIGHT_SPILL_CUSTOM line, matched
# per line in XPlaneLight.write's output.  Group 1 is everything up
# to the first colour token (keyword + 3 position tokens), group 2
# is everything after the alpha token (size, direction/uv, dataref).
_SPILL_ALPHA_LINE_RE = re.compile(
    r"^(\s*LIGHT_(?:SPILL_)?CUSTOM\s+\S+\s+\S+\s+\S+\s+)"
    r"\S+\s+\S+\s+\S+\s+\S+(.*)$")


def patch_state() -> str:
    """One-line status for the import report ("applied (XPlane2Blender 4.5.0, ...)", ...)."""
    return _patch_state


def f1_hook_state() -> str:
    """One-line status of the optional F1 keyframe-cache hook (P9)."""
    return _f1_hook_state


def photometric_cd_hook_state() -> str:
    """One-line status of the optional photometric "cd" hook (P13)."""
    return _photometric_hook_state


def photometric_cd_hook_active() -> bool:
    """True when the P13 hook is installed and photometric LIGHT_PARAM
    intensities roundtrip with their "cd" suffix (0.14.1, Fix A).

    The importer checks this after ensure_patched() and falls back to
    the 0.14.0 behaviour (strip the suffix at import) when it is
    False, so an export can still succeed without the unit."""
    return _photometric_hook_state in ("installed", "already installed")


def spill_alpha_hook_state() -> str:
    """One-line status of the optional spill-alpha hook (P14)."""
    return _spill_alpha_hook_state


def spill_alpha_hook_active() -> bool:
    """True when the P14 hook is installed and LIGHT_CUSTOM /
    LIGHT_SPILL_CUSTOM alpha roundtrips exactly (0.14.2).

    The importer checks this after ensure_patched() and falls back to
    the 0.14.1 behaviour (alpha folded into the RGB, the re-export
    writes alpha 1 / Blender's default energy) when it is False, so
    an export can still succeed without the exact alpha."""
    return _spill_alpha_hook_state in ("installed", "already installed")



def specular_hook_state() -> str:
    """One-line status of the optional specular hook (P15)."""
    return _specular_hook_state

def is_patched() -> bool:
    return _patched


def _placement_offset_matrix(blender_object):
    """Blender-space placement matrix recorded on a placed root, else None.

    0.13.0 (REGRESSION-0.13 F2): the importer tags a root placed by
    .acf import with ``xplane_acf_prt_ref`` = [x, y, z, the, psi, phi]
    (feet / degrees, as written in the slot).  The matrix is rebuilt
    with the importer's own :func:`xplane_obj_importer.parser.
    acf_offset_matrix` — the exact function :func:`_apply_acf_placement`
    used — so the subtraction in :func:`_placement_for_static_anim`
    cancels the placement bit-for-bit (up to float noise, far below
    the Fix-B epsilons).  Any missing, malformed or unimportable tag
    returns None, which leaves the root's full transform in place
    (the pre-0.13.0 behaviour): a bad tag can never break an export.
    """
    try:
        prt = blender_object.get("xplane_acf_prt_ref")
    except Exception:
        return None
    if prt is None:
        return None
    try:
        values = [float(v) for v in prt]
        if len(values) != 6:
            return None
    except Exception:
        return None
    try:
        from xplane_obj_importer.parser import acf_offset_matrix
        rows = acf_offset_matrix(*values)
        from mathutils import Matrix
        return Matrix((
            (rows[0], rows[1], rows[2], rows[3]),
            (rows[4], rows[5], rows[6], rows[7]),
            (rows[8], rows[9], rows[10], rows[11]),
            (rows[12], rows[13], rows[14], rows[15]),
        ))
    except Exception:
        return None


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


def _install_f1_keyframe_hook():
    """Install optional hook P9: clear the stale keyframe cache (0.13.0, F1).

    Stock XPlane2Blender keeps a module-level cache
    ``xplane_file._all_keyframe_infos``, keyed by scene name.
    ``_pre_scan_all_keyframes()`` returns the stale cache when the scene
    name is already present, and the cache is cleared only in
    ``createFilesFromBlenderRootObjects`` (plural — the path the export
    OPERATOR uses, with the comment "Without this the cache never gets
    cleared and no new animations are exported without a restart").
    The singular ``createFileFromBlenderRootObject`` (direct API) never
    clears it, so a second import→export in one session exports the
    second file with zero ANIM blocks — its rig is intact, the
    exporter just never rescans.

    P9 wraps the singular function so it clears the cache before
    delegating — the same ``.clear()`` the plural function already
    does.  It is OPTIONAL: if the cache attribute or the singular
    function is missing or has an incompatible shape, ONLY this hook
    is skipped (the reason is recorded) and the rest of the patch
    applies normally; it can never cause the whole patch to be
    refused.  The clear is skipped when the wrapper is called from
    the plural function itself (it clears the cache at the end of its
    own run, and clearing per root would rescan the keyframes once
    per root — the "hotpath" ``_pre_scan`` exists to avoid exactly
    that).  Any failure inside the wrapper defaults to clearing
    (correct, just slower) and never breaks the export call.

    Returns a short note for :func:`patch_state`.  Never raises.
    """
    global _f1_hook_state
    try:
        from io_xplane2blender.xplane_types import xplane_file
    except Exception as exc:  # noqa: BLE001 - import layout differs
        _f1_hook_state = f"skipped: could not import xplane_file ({exc})"
        return _f1_hook_state
    singular = getattr(xplane_file, "createFileFromBlenderRootObject", None)
    if not callable(singular):
        _f1_hook_state = "skipped: createFileFromBlenderRootObject is missing"
        return _f1_hook_state
    if getattr(singular, "_xplane_patch_f1", False):
        _f1_hook_state = "already installed"
        return _f1_hook_state
    cache = getattr(xplane_file, "_all_keyframe_infos", None)
    if cache is None or not callable(getattr(cache, "clear", None)):
        _f1_hook_state = "skipped: _all_keyframe_infos cache is missing"
        return _f1_hook_state
    try:
        params = list(inspect.signature(singular).parameters.values())
    except (TypeError, ValueError):
        params = None  # cannot introspect: presence is the check
    if params is not None:
        positional = [p for p in params
                      if p.kind in (p.POSITIONAL_ONLY,
                                    p.POSITIONAL_OR_KEYWORD)]
        required = sum(1 for p in positional
                       if p.default is inspect.Parameter.empty)
        has_varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
        if required > 2 or (len(positional) < 2 and not has_varargs):
            _f1_hook_state = (
                "skipped: createFileFromBlenderRootObject has an "
                "incompatible signature")
            return _f1_hook_state

    def _singular_with_cache_clear(potential_root, view_layer):
        try:
            frame = inspect.currentframe()
            try:
                caller = frame.f_back if frame is not None else None
                depth = 0
                from_plural = False
                while caller is not None and depth < 64:
                    if (caller.f_code.co_name
                            == "createFilesFromBlenderRootObjects"):
                        from_plural = True
                        break
                    caller = caller.f_back
                    depth += 1
                if not from_plural:
                    cache_now = getattr(
                        xplane_file, "_all_keyframe_infos", None)
                    if cache_now is not None:
                        cache_now.clear()
            finally:
                del frame
        except Exception:
            try:
                cache_now = getattr(xplane_file, "_all_keyframe_infos", None)
                if cache_now is not None:
                    cache_now.clear()
            except Exception:
                pass
        return singular(potential_root, view_layer)

    _singular_with_cache_clear._xplane_patch_f1 = True
    try:
        xplane_file.createFileFromBlenderRootObject = _singular_with_cache_clear
    except Exception as exc:  # noqa: BLE001 - wrap must never break export
        _f1_hook_state = f"skipped: could not wrap the export entry ({exc})"
        return _f1_hook_state
    _f1_hook_state = "installed"
    return _f1_hook_state


def _install_photometric_cd_hook():
    """Install optional hook P13: let XP12 photometric LIGHT_PARAM
    intensities roundtrip with their "cd" suffix (0.14.1, Fix A).

    Stock XPlane2Blender rejects a ``Ncd`` parameter token: for a
    known param light ``XPlaneLight.collect`` runs ``float()`` over
    every token from the Blender params string and logs an error over
    the first non-numeric one, which cancels the whole export
    (0 bytes) — the pre-0.14.0 behaviour.  The importer therefore
    keeps the verbatim ``Ncd`` token in ``data.xplane.params``
    (``XPlaneLight.__init__`` captures that string into
    ``self.params``, which ``write()`` emits verbatim), and this hook
    wraps ``collect`` so that, only for a light the importer tagged
    with the ``xplane_light_photometric_cd`` custom property, the
    suffix is stripped from the Blender property for the duration of
    the original ``collect()`` and restored in a ``finally``.  The
    original ``collect`` then validates plain numbers and fills
    ``record_completed`` from them, while ``write()`` still emits the
    captured ``Ncd`` token.

    OPTIONAL like P9: a missing ``XPlaneLight``/``collect`` or an
    incompatible shape skips ONLY this hook (the reason is recorded)
    and never refuses the rest of the patch; the importer then falls
    back to stripping the suffix at import (the 0.14.0 behaviour).
    Any failure inside the wrapper restores the original params
    string and never breaks the export call.
    """
    global _photometric_hook_state
    try:
        from io_xplane2blender.xplane_constants import LIGHT_PARAM
        from io_xplane2blender.xplane_types import xplane_light
    except Exception as exc:  # noqa: BLE001 - import layout differs
        _photometric_hook_state = (
            f"skipped: could not import xplane_light ({exc})")
        return _photometric_hook_state
    original = getattr(xplane_light.XPlaneLight, "collect", None)
    if not callable(original):
        _photometric_hook_state = "skipped: XPlaneLight.collect is missing"
        return _photometric_hook_state
    if getattr(original, "_xplane_patch_p13", False):
        _photometric_hook_state = "already installed"
        return _photometric_hook_state
    try:
        params = list(inspect.signature(original).parameters.values())
    except (TypeError, ValueError):
        params = None  # cannot introspect: presence is the check
    if params is not None:
        positional = [p for p in params
                      if p.kind in (p.POSITIONAL_ONLY,
                                    p.POSITIONAL_OR_KEYWORD)]
        required = sum(1 for p in positional
                       if p.default is inspect.Parameter.empty)
        has_varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
        if required > 1 or (len(positional) < 1 and not has_varargs):
            _photometric_hook_state = (
                "skipped: XPlaneLight.collect has an "
                "incompatible signature")
            return _photometric_hook_state

    def _collect_with_photometric_cd(self):
        xp = None
        original_params = None
        try:
            bl_obj = getattr(self, "blenderObject", None)
            if (bl_obj is not None
                    and bl_obj.get("xplane_light_photometric_cd")
                    and getattr(self, "lightType", None) == LIGHT_PARAM):
                data = getattr(bl_obj, "data", None)
                xp = getattr(data, "xplane", None) if data is not None else None
                if xp is not None:
                    original_params = xp.params
                    stripped = " ".join(
                        _strip_cd_token(tok)
                        for tok in original_params.split())
                    if stripped != original_params:
                        xp.params = stripped
        except Exception:
            # Never let the strip itself break the export: run the
            # original collect with the params untouched.
            original_params = None
        try:
            return original(self)
        finally:
            if original_params is not None and xp is not None:
                try:
                    xp.params = original_params
                except Exception:
                    pass

    _collect_with_photometric_cd._xplane_patch_p13 = True
    try:
        xplane_light.XPlaneLight.collect = _collect_with_photometric_cd
    except Exception as exc:  # noqa: BLE001 - wrap must never break export
        _photometric_hook_state = (
            f"skipped: could not wrap XPlaneLight.collect ({exc})")
        return _photometric_hook_state
    _photometric_hook_state = "installed"
    return _photometric_hook_state


def _install_spill_alpha_hook():
    """Install optional hook P14: let LIGHT_CUSTOM / LIGHT_SPILL_CUSTOM
    alpha roundtrip exactly (0.14.2).

    Stock XPlane2Blender cannot reproduce the alpha in slot 4: the
    LIGHT_CUSTOM write emits ``self.energy`` — the Blender light
    energy, default 10 — in that slot, and the LIGHT_SPILL_CUSTOM
    params dataclass (``xplane_light.py``) hardcodes its ``a``
    property to 1 while ``collect`` fills R G B from the (folded)
    Blender colour.  The importer therefore keeps the original
    R G B A tokens verbatim on the object (custom property
    ``xplane_light_spill_rgba``) and this hook wraps
    ``XPlaneLight.write`` so that, only for a light the importer
    tagged with the ``xplane_light_spill_alpha_exact`` custom
    property, those four tokens are substituted back into the
    emitted LIGHT_CUSTOM / LIGHT_SPILL_CUSTOM line.  Everything
    else on the line — position, size, direction, width, dataref —
    keeps the stock values, and the Blender preview colour stays
    the folded one (visually identical).

    OPTIONAL like P9/P13: a missing ``XPlaneLight``/``write`` or an
    incompatible shape skips ONLY this hook (the reason is
    recorded) and never refuses the rest of the patch; the importer
    then falls back to the 0.14.1 behaviour (folded RGB, alpha 1 /
    default energy).  Any failure inside the wrapper returns the
    original output untouched and never breaks the export call.
    """
    global _spill_alpha_hook_state
    try:
        from io_xplane2blender.xplane_constants import (
            LIGHT_CUSTOM, LIGHT_SPILL_CUSTOM)
        from io_xplane2blender.xplane_types import xplane_light
    except Exception as exc:  # noqa: BLE001 - import layout differs
        _spill_alpha_hook_state = (
            f"skipped: could not import xplane_light ({exc})")
        return _spill_alpha_hook_state
    original = getattr(xplane_light.XPlaneLight, "write", None)
    if not callable(original):
        _spill_alpha_hook_state = "skipped: XPlaneLight.write is missing"
        return _spill_alpha_hook_state
    if getattr(original, "_xplane_patch_p14", False):
        _spill_alpha_hook_state = "already installed"
        return _spill_alpha_hook_state
    try:
        params = list(inspect.signature(original).parameters.values())
    except (TypeError, ValueError):
        params = None  # cannot introspect: presence is the check
    if params is not None:
        positional = [p for p in params
                      if p.kind in (p.POSITIONAL_ONLY,
                                    p.POSITIONAL_OR_KEYWORD)]
        required = sum(1 for p in positional
                       if p.default is inspect.Parameter.empty)
        has_varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
        if required > 1 or (len(positional) < 1 and not has_varargs):
            _spill_alpha_hook_state = (
                "skipped: XPlaneLight.write has an "
                "incompatible signature")
            return _spill_alpha_hook_state

    def _write_with_spill_alpha(self):
        out = original(self)
        try:
            if not isinstance(out, str):
                return out
            bl_obj = getattr(self, "blenderObject", None)
            if (bl_obj is None
                    or not bl_obj.get("xplane_light_spill_alpha_exact")
                    or getattr(self, "lightType", None)
                    not in (LIGHT_CUSTOM, LIGHT_SPILL_CUSTOM)):
                return out
            rgba = str(bl_obj.get("xplane_light_spill_rgba") or "")
            tokens = rgba.split()
            if len(tokens) != 4:
                return out
            fixed = []
            for line in out.split("\n"):
                match = _SPILL_ALPHA_LINE_RE.match(line)
                if match is None:
                    fixed.append(line)
                else:
                    fixed.append(match.group(1) + " ".join(tokens)
                                 + match.group(2))
            return "\n".join(fixed)
        except Exception:
            # Never let the substitution itself break the export:
            # return the original output untouched.
            return out

    _write_with_spill_alpha._xplane_patch_p14 = True
    try:
        xplane_light.XPlaneLight.write = _write_with_spill_alpha
    except Exception as exc:  # noqa: BLE001 - wrap must never break export
        _spill_alpha_hook_state = (
            f"skipped: could not wrap XPlaneLight.write ({exc})")
        return _spill_alpha_hook_state
    _spill_alpha_hook_state = "installed"
    return _spill_alpha_hook_state



def _install_specular_hook():
    """Install optional hook P15: restore the effective specular level
    (``GLOBAL_specular`` / ``ATTR_shiny_rat``) for the material
    classes stock XPlane2Blender never writes ``ATTR_shiny_rat`` for
    (0.14.2).

    Stock ``XPlaneMaterial.collect`` sets ``ATTR_shiny_rat`` from
    ``mat.specular_intensity`` only when the material is neither a
    cockpit material (``cockpit_feature != none``) nor effectively
    normal-metalness (``xplane_material.py`` ``collect()``); for a
    metalness file the header writes ``GLOBAL_specular 1`` instead
    (``xplane_header.py:921-930``) — and only when the export type
    yields a valid reference material, which a cockpit-type export
    with no drawable non-panel material does not.  The importer
    already computes the effective level per the OBJ spec (explicit
    ``ATTR_shiny_rat`` wins over the file-global ``GLOBAL_specular``)
    and stores it in ``mat.specular_intensity``; this hook wraps
    ``collect`` so that, only for a material the importer marked with
    the ``xplane_obj_importer_specular`` custom property, and only
    when the original left ``ATTR_shiny_rat`` unset and the material
    draws, the attribute is set to that level after the original
    runs.  A metalness material at level 1.0 stays silent: the header
    already recorded ``ATTR_shiny_rat = 1.0`` in the writer's
    ``written`` map, so ``canWriteAttribute`` drops the identical
    per-material line; a per-batch override (e.g. 0.2 under a 1.0
    header) is written, restoring the batch.  Materials without the
    marker — including every native XPlane2Blender material — keep
    stock behaviour exactly.

    OPTIONAL like P9/P13: a missing ``XPlaneMaterial``/``collect`` or
    an incompatible shape skips ONLY this hook (the reason is
    recorded) and never refuses the rest of the patch.  Any failure
    inside the wrapper is logged and never breaks the export call.
    """
    global _specular_hook_state
    try:
        from io_xplane2blender.xplane_helpers import logger
        from io_xplane2blender.xplane_types import xplane_material
    except Exception as exc:  # noqa: BLE001 - import layout differs
        _specular_hook_state = (
            f"skipped: could not import xplane_material ({exc})")
        return _specular_hook_state
    original = getattr(xplane_material.XPlaneMaterial, "collect", None)
    if not callable(original):
        _specular_hook_state = "skipped: XPlaneMaterial.collect is missing"
        return _specular_hook_state
    if getattr(original, "_xplane_patch_p15", False):
        _specular_hook_state = "already installed"
        return _specular_hook_state
    try:
        params = list(inspect.signature(original).parameters.values())
    except (TypeError, ValueError):
        params = None  # cannot introspect: presence is the check
    if params is not None:
        positional = [p for p in params
                      if p.kind in (p.POSITIONAL_ONLY,
                                    p.POSITIONAL_OR_KEYWORD)]
        required = sum(1 for p in positional
                       if p.default is inspect.Parameter.empty)
        has_varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
        if required > 1 or (len(positional) < 1 and not has_varargs):
            _specular_hook_state = (
                "skipped: XPlaneMaterial.collect has an "
                "incompatible signature")
            return _specular_hook_state

    def _collect_with_specular(self):
        original(self)
        try:
            mat = getattr(self, "blenderMaterial", None)
            if mat is None:
                return
            if not mat.get("xplane_obj_importer_specular"):
                return
            xplane = getattr(mat, "xplane", None)
            if xplane is not None and not getattr(xplane, "draw", True):
                return
            attr = self.attributes["ATTR_shiny_rat"]
            if attr is None or attr.getValue() is not None:
                return
            attr.setValue(max(0.0, min(1.0, float(mat.specular_intensity))))
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: specular restore failed "
                f"(unpatched behaviour): {exc}")

    _collect_with_specular._xplane_patch_p15 = True
    try:
        xplane_material.XPlaneMaterial.collect = _collect_with_specular
    except Exception as exc:  # noqa: BLE001 - wrap must never break export
        _specular_hook_state = (
            f"skipped: could not wrap XPlaneMaterial.collect ({exc})")
        return _specular_hook_state
    _specular_hook_state = "installed"
    return _specular_hook_state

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
            xplane_commands,
            xplane_header,
            xplane_manipulator,
            xplane_material,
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
    # getFirstAnimatedParent, getBlenderWorldMatrix), the material
    # cockpit collection (P10, 0.14.0 C3), plus the five methods the
    # patch wraps.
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
        (xplane_material.XPlaneMaterial, "collectCockpitAttributes", 2),
        (xplane_commands.XPlaneCommands, "writeReseters", 2),
        (xplane_manipulator.XPlaneManipulator, "collect", 1),
    )
    reason = _hook_points_ok(hook_points)
    if reason is not None:
        _patch_state = (
            "skipped: XPlane2Blender "
            f"{version_str} internals do not match the expected hook "
            f"points ({reason}); patch not applied (LINES / LOAD_CENTER / "
            "RAIN_friction / THERMAL_source / device channel -1 / "
            "ATTR_hud_reset / ATTR_manip_noop cursor / ATTR_cockpit_hud "
            "will not export)"
        )
        return False

    _orig_mesh_init = xplane_mesh.XPlaneMesh.__init__
    _orig_collect = xplane_mesh.XPlaneMesh.collectXPlaneObjects
    _orig_write_vertices = xplane_mesh.XPlaneMesh.writeVertices
    _orig_prim_write = xplane_primitive.XPlanePrimitive.write
    _orig_header_init = xplane_header.XPlaneHeader._init
    _orig_prefix = xplane_bone.XPlaneBone.writeAnimationPrefix
    _orig_suffix = xplane_bone.XPlaneBone.writeAnimationSuffix
    _orig_collect_cockpit = (
        xplane_material.XPlaneMaterial.collectCockpitAttributes)
    _orig_write_resetters = xplane_commands.XPlaneCommands.writeReseters
    _orig_manip_collect = xplane_manipulator.XPlaneManipulator.collect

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

        For a root tagged with an .acf placement offset
        (``xplane_acf_prt_ref``) the matrix is the RESIDUAL after
        subtracting that offset (0.13.0, REGRESSION-0.13 F2) — a root
        sitting exactly at its placement measures identity and emits
        nothing, while a further user move exports its residual.
        Untagged roots measure their full world matrix, as before.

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
            # 0.13.0 (REGRESSION-0.13 F2): subtract a tagged .acf
            # placement offset first — placement is display-only and
            # must never leak into the export (the double-offset trap).
            # A root sitting exactly at its placement then measures
            # identity and emits nothing; a further user move survives
            # as the residual.  Untagged roots keep the full matrix.
            offset = _placement_offset_matrix(bo)
            if offset is not None:
                try:
                    matrix = offset.inverted() @ matrix
                except Exception:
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

    # P10 — device lighting channel (0.14.0, C3).  XPlane2Blender's
    # device_lighting_channel IntProperty has min=0, so a file channel
    # of -1 clamps to 0 on assignment and the re-export writes 0.  The
    # importer keeps the true channel on the material as the
    # xplane_device_lighting_channel custom property; restore it into
    # the ATTR_cockpit_device value the original just collected.
    # Materials without the property are untouched.  Any failure keeps
    # the original (clamped) value — never breaks the export.
    #
    # P10 extension — ATTR_cockpit_hud restore (0.14.1, FIX-B).  Stock
    # XPlane2Blender declares the attribute in the material's
    # cockpitAttributes but no code path ever sets it, so a file
    # carrying ATTR_cockpit_hud (the F-14's legacy HUD quad) loses
    # it on re-export.  The importer keeps the flag on the material
    # as the xplane_cockpit_hud custom property; restore it into
    # the collected cockpit attribute.  Materials without the
    # property are untouched; any failure keeps the original
    # (dropped) value — never breaks the export.
    def _collect_cockpit(self, mat):
        _orig_collect_cockpit(self, mat)
        try:
            if mat.get("xplane_cockpit_hud"):
                attr = self.cockpitAttributes.get("ATTR_cockpit_hud")
                if attr is not None:
                    attr.setValue(True)
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: ATTR_cockpit_hud restore failed, "
                f"attribute dropped (unpatched behaviour): {exc}")
        try:
            channel = mat.get("xplane_device_lighting_channel")
            if channel is None:
                return
            attr = self.cockpitAttributes.get("ATTR_cockpit_device")
            if attr is None:
                return
            value = attr.value
            if (isinstance(value, (list, tuple)) and value
                    and isinstance(value[0], (list, tuple))
                    and len(value[0]) >= 3):
                value[0][2] = int(channel)
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: device lighting channel restore "
                f"failed, clamped value kept: {exc}")

    # P12 — ATTR_manip_noop cursor (0.14.0, C6).  Stock collect builds
    # value=() for a noop, so the file's cursor is dropped.  The
    # importer keeps it on the Blender object as
    # xplane_manip_noop_cursor; restore it into the collected
    # attribute value (a 1-tuple, the form collect stores for the
    # other manipulator types).  Non-noop manipulators and objects
    # without the property are untouched; any failure keeps the
    # original (bare) line.
    def _manip_collect(self):
        _orig_manip_collect(self)
        try:
            if getattr(self, "type", None) != "noop":
                return
            prim = getattr(self, "xplanePrimative", None)
            bl_obj = getattr(prim, "blenderObject", None) if prim is not None else None
            if bl_obj is None:
                return
            cursor = bl_obj.get("xplane_manip_noop_cursor")
            if not cursor:
                return
            attr = prim.cockpitAttributes.get("ATTR_manip_noop")
            if attr is None:
                return
            attr.value = [(str(cursor),)]
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: ATTR_manip_noop cursor restore "
                f"failed, bare line kept: {exc}")

    # P11 — ATTR_hud_reset (0.14.0, C2).  Stock writeReseters never
    # emits it: the WHITE_LIST hack makes every incoming object
    # "carry" ATTR_hud_glass, so the reset condition never fires and
    # HUD state leaks into every following mesh.  Emit the reset here
    # when HUD state is currently effective and the incoming object
    # does not set it, and update the written-state map the same way
    # the original would have (reset in, setter out).  Objects that
    # set HUD glass, and exports with no HUD state at all, are
    # untouched; any failure keeps the original output.
    def _write_resetters(self, xplaneObject):
        out = _orig_write_resetters(self, xplaneObject)
        try:
            if not self.written.get("ATTR_hud_glass"):
                return out
            hud = False
            try:
                attrs = getattr(xplaneObject, "attributes", None)
                attr = attrs.get("ATTR_hud_glass") if attrs is not None else None
                hud = bool(attr.getValue()) if attr is not None else False
            except Exception:
                hud = False
            if hud:
                return out
            indent = xplaneObject.xplaneBone.getIndent()
            out += indent + "ATTR_hud_reset\n"
            self.written["ATTR_hud_reset"] = True
            self.written.pop("ATTR_hud_glass", None)
        except Exception as exc:  # noqa: BLE001 - never break export
            logger.error(
                "xplane_patch_xp2b: ATTR_hud_reset failed, HUD state "
                f"may leak into the following mesh: {exc}")
        return out

    xplane_mesh.XPlaneMesh.__init__ = _mesh_init
    xplane_mesh.XPlaneMesh.collectXPlaneObjects = _collect
    xplane_mesh.XPlaneMesh.writeVertices = _write_vertices
    xplane_primitive.XPlanePrimitive.write = _prim_write
    xplane_header.XPlaneHeader._init = _header_init
    xplane_bone.XPlaneBone.writeAnimationPrefix = _prefix
    xplane_bone.XPlaneBone.writeAnimationSuffix = _suffix
    xplane_material.XPlaneMaterial.collectCockpitAttributes = (
        _collect_cockpit)
    xplane_commands.XPlaneCommands.writeReseters = _write_resetters
    xplane_manipulator.XPlaneManipulator.collect = _manip_collect

    # P9 — optional F1 keyframe-cache hook (0.13.0): it can only ever
    # skip itself, never refuse the patch above.
    f1_note = _install_f1_keyframe_hook()

    # P13 — optional photometric "cd" hook (0.14.1, Fix A): same rule —
    # it can only ever skip itself, never refuse the patch above.
    p13_note = _install_photometric_cd_hook()

    # P14 — optional spill-alpha hook (0.14.2): same rule — it can
    # only ever skip itself, never refuse the patch above.
    p14_note = _install_spill_alpha_hook()

    # P15 — optional specular hook (0.14.2): same rule — it can only
    # ever skip itself, never refuse the patch above.
    p15_note = _install_specular_hook()

    _patched = True
    _patch_state = (f"applied (XPlane2Blender {version_str}, "
                    f"incl. root placement; F1 cache hook: {f1_note}; "
                    f"photometric cd hook: {p13_note}; "
                    f"spill alpha hook: {p14_note}; specular hook: {p15_note})")
    return True


def _vec_b_to_x(vec):
    """Blender (x, y, z) -> X-Plane (x, z, -y), as XP2B's vec_b_to_x."""
    return (vec[0], vec[2], -vec[1])
