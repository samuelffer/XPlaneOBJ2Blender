"""Parser for the X-Plane OBJ8 text format (OBJ8, not Wavefront OBJ).

This module is deliberately independent from Blender so it can be tested with a
normal Python interpreter.  It turns the static, visible geometry of an OBJ8
file into renderer-agnostic buffers:

* positions/normals are converted to Blender's coordinate system and metres;
* UV coordinates are kept in X-Plane's bottom-left origin (same as Blender);
* triangle winding is reversed because OBJ8 uses clockwise front faces while
  Blender uses counter-clockwise front faces;
* static ANIM_trans/ANIM_rotate placement transforms are always applied so
  parts stored around their local pivot (landing gear doors, control surfaces,
  armature-driven meshes, ...) land where the artist modelled them.  Keyframed
  animation blocks (ANIM_rotate_begin/.../end, ANIM_trans_begin/.../end) are
  evaluated at dataref value 0 by default, following OBJ8 semantics: exporters
  such as XPlane2Blender store geometry in the dataref-zero frame and put the
  part's mounting orientation / pivot placement into the key curves (bias
  keys at 0), so leaving those blocks out twists spoilers, flaps and slats.
  Gear datarefs are the one exception: they are posed on the ground (gear
  down, doors open, oleo half compressed) so the static model looks parked.
  Pass ``animation_value`` to evaluate every keyframed block at a chosen
  dataref value instead;
* only the first (nearest / most detailed) LOD is emitted;
* geometry with ATTR_draw_disable is skipped unless include_hidden is set;
* texture and material state is captured per triangle as a MaterialSpec.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np
except Exception:  # numpy is bundled with Blender 4.1; plain CPython may lack it
    _np = None

VERSION = "0.9.0"

# 0.8.1: numpy fast path (emit_tris) uses this threshold; below it the
# pure-Python path is cheaper.  Tests patch it (0 to force numpy, a huge
# number to force pure Python) and compare both paths.
# 0.11.0 (SPEED-AUDIT H2): lowered 512 -> 0 — measured -41% of parse on
# C90B_cockpit2 (0.744 s -> 0.439 s) with byte-identical digests; the
# numpy path already wins at every batch size (see threshold_experiment).
_NUMPY_MIN_TRIS = 0


class XPlaneObjError(Exception):
    """Raised when a file cannot be interpreted as an X-Plane OBJ8 model."""


# ---------------------------------------------------------------------------
# Small 4x4 matrix helpers (row-major tuples of 16 floats)
# ---------------------------------------------------------------------------

IDENTITY = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def mat_mul(a: Sequence[float], b: Sequence[float]) -> Tuple[float, ...]:
    return (
        a[0] * b[0] + a[1] * b[4] + a[2] * b[8] + a[3] * b[12],
        a[0] * b[1] + a[1] * b[5] + a[2] * b[9] + a[3] * b[13],
        a[0] * b[2] + a[1] * b[6] + a[2] * b[10] + a[3] * b[14],
        a[0] * b[3] + a[1] * b[7] + a[2] * b[11] + a[3] * b[15],
        a[4] * b[0] + a[5] * b[4] + a[6] * b[8] + a[7] * b[12],
        a[4] * b[1] + a[5] * b[5] + a[6] * b[9] + a[7] * b[13],
        a[4] * b[2] + a[5] * b[6] + a[6] * b[10] + a[7] * b[14],
        a[4] * b[3] + a[5] * b[7] + a[6] * b[11] + a[7] * b[15],
        a[8] * b[0] + a[9] * b[4] + a[10] * b[8] + a[11] * b[12],
        a[8] * b[1] + a[9] * b[5] + a[10] * b[9] + a[11] * b[13],
        a[8] * b[2] + a[9] * b[6] + a[10] * b[10] + a[11] * b[14],
        a[8] * b[3] + a[9] * b[7] + a[10] * b[11] + a[11] * b[15],
        a[12] * b[0] + a[13] * b[4] + a[14] * b[8] + a[15] * b[12],
        a[12] * b[1] + a[13] * b[5] + a[14] * b[9] + a[15] * b[13],
        a[12] * b[2] + a[13] * b[6] + a[14] * b[10] + a[15] * b[14],
        a[12] * b[3] + a[13] * b[7] + a[14] * b[11] + a[15] * b[15],
    )


def mat_translation(x: float, y: float, z: float) -> Tuple[float, ...]:
    return (
        1.0, 0.0, 0.0, x,
        0.0, 1.0, 0.0, y,
        0.0, 0.0, 1.0, z,
        0.0, 0.0, 0.0, 1.0,
    )


def mat_rotation(axis: Sequence[float], degrees: float) -> Tuple[float, ...]:
    """Right-handed rotation around an arbitrary axis (Rodrigues)."""
    ax, ay, az = axis
    length = math.sqrt(ax * ax + ay * ay + az * az)
    if length <= 1e-12:
        return IDENTITY
    ax, ay, az = ax / length, ay / length, az / length
    rad = math.radians(degrees)
    c = math.cos(rad)
    s = math.sin(rad)
    t = 1.0 - c
    return (
        c + ax * ax * t, ax * ay * t - az * s, ax * az * t + ay * s, 0.0,
        ay * ax * t + az * s, c + ay * ay * t, ay * az * t - ax * s, 0.0,
        az * ax * t - ay * s, az * ay * t + ax * s, c + az * az * t, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )


def mat_inverse_rigid(m: Sequence[float]) -> Tuple[float, ...]:
    """Inverse of a rigid (rotation + translation) row-major 4x4 matrix."""
    r00, r01, r02 = m[0], m[1], m[2]
    r10, r11, r12 = m[4], m[5], m[6]
    r20, r21, r22 = m[8], m[9], m[10]
    tx, ty, tz = m[3], m[7], m[11]
    # R^T (rotation is orthonormal) and -R^T t.
    return (
        r00, r10, r20, -(r00 * tx + r10 * ty + r20 * tz),
        r01, r11, r21, -(r01 * tx + r11 * ty + r21 * tz),
        r02, r12, r22, -(r02 * tx + r12 * ty + r22 * tz),
        0.0, 0.0, 0.0, 1.0,
    )


def mat_insert_after(base: Sequence[float], middle: Sequence[float],
                     current: Sequence[float]) -> Tuple[float, ...]:
    """Return ``base @ middle @ base^-1 @ current``.

    ``current`` is ``base @ later_commands``.  This inserts ``middle`` at the
    position in the command stream where a keyframed block began, even though
    its values are only known after the closing ``ANIM_*_end`` command.
    """
    if base == IDENTITY:
        return mat_mul(middle, current)
    return mat_mul(base, mat_mul(middle, mat_mul(mat_inverse_rigid(base), current)))


# X-Plane (X right, Y up, Z back) -> Blender (X right, Y forward, Z up).
# xp (x, y, z) -> blender (x, -z, y)
def xp_to_blender_vec(x: float, y: float, z: float) -> Tuple[float, float, float]:
    return (x, -z, y)


def _finite(v: float) -> bool:
    return math.isfinite(v)


def _as_float(token: str, default: float = 0.0) -> float:
    try:
        value = float(token)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _as_int(token: str, default: int = 0) -> int:
    try:
        return int(token)
    except (TypeError, ValueError):
        try:
            return int(float(token))
        except (TypeError, ValueError):
            return default


def _manip_token(token: str):
    """One ATTR_manip_* parameter token: numbers become float, the rest
    (cursors, datarefs, commands, tooltip words) stay str."""
    try:
        value = float(token)
    except (TypeError, ValueError):
        return token
    return value if math.isfinite(value) else token


def _strip_comment_tokens(tokens: Sequence[str]) -> List[str]:
    """Drop an inline ``#`` comment: tokens from the first one starting
    with ``#`` onwards are comment text, not parameters."""
    out: List[str] = []
    for tok in tokens:
        if tok.startswith("#"):
            break
        out.append(tok)
    return out


# 0.14.0 (B1) / 0.14.1 (Fix A): XP12 photometric LIGHT_PARAM
# intensities carry a candela suffix, e.g. ``765000cd``.  XPlane2Blender
# validates every LIGHT_PARAM token with float() in
# ``XPlaneLight.collect`` and cancels the WHOLE export (0 bytes) over
# one such token — which is why 0.14.0 (B1) stripped the suffix at
# parse time and kept only the number.  That made the re-export write
# plain intensities, which X-Plane 12 reads as legacy brightness, so
# photometric lights rendered as giant glows (F-14, 2026-12-27).
# 0.14.1 (Fix A) keeps the suffix: the parser records the tokens
# verbatim and flags the record (``LightRecord.photometric_cd``), and
# the bundled XP2B patch (hook P13 in ``xplane_patch_xp2b``) strips
# the suffix only for the duration of XP2B's own float() validation,
# so the verbatim ``Ncd`` token is what the exporter writes.  No
# intensity value is invented or changed.
_PHOTOMETRIC_CD_RE = re.compile(
    r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)cd$")


def _strip_photometric_suffix(token: str) -> Tuple[str, bool]:
    """Strip a trailing ``cd`` (candela) unit from a numeric token.

    Returns ``(token, changed)``; non-numeric tokens pass through
    untouched (``g1000n1`` etc. are datarefs, not intensities).

    0.14.1 (Fix A): kept for the importer's fallback path — when the
    P13 patch hook cannot install, the Blender side strips the suffix
    (the 0.14.0 behaviour) instead of letting the export fail.  The
    parser itself no longer strips: ``LightRecord.params`` keeps the
    suffix verbatim."""
    match = _PHOTOMETRIC_CD_RE.match(token)
    if match is None:
        return token, False
    return match.group(1), True


def strip_photometric_suffixes(params: str) -> str:
    """Strip every ``cd`` suffix from a LIGHT_PARAM params string.

    0.14.1 (Fix A): the fallback used by the Blender side when the P13
    patch hook is not active — the 0.14.0 (B1) behaviour, kept so an
    export can still succeed (without the unit) instead of failing.
    Non-numeric tokens pass through untouched."""
    return " ".join(
        _strip_photometric_suffix(tok)[0] for tok in params.split())


# Typed ATTR_manip_* subtypes (XPlane2Blender 4.5.0, xplane_constants.py).
# "drag_axis_detent" / "drag_rotate_detent" are NOT file keywords: the file
# writes drag_axis / drag_rotate plus ATTR_axis_detented (or a detent bone),
# and the type is derived.  "none" clears the active manipulator, "wheel" /
# "keyframe" are companions, "device" has no typed equivalent (verbatim).
_MANIP_TYPES = {
    "drag_xy", "drag_axis", "drag_axis_pix", "command", "command_axis",
    "command_knob", "command_knob2", "command_switch_up_down",
    "command_switch_up_down2", "command_switch_left_right",
    "command_switch_left_right2", "push", "radio", "delta", "wrap",
    "toggle", "axis_knob", "axis_switch_up_down", "axis_switch_left_right",
    "noop", "drag_rotate",
}


# 0.11.0 (DESIGN-0.11 A2/A6): valid ATTR_hard surface names (the OBJ8
# spec's 10 names plus XP2B-only "smooth", the only correct encoding for
# a bare ATTR_hard) and valid ATTR_layer_group names (lowercase, as
# XPlane2Blender writes them).
_HARD_SURFACES = {
    "water", "concrete", "asphalt", "grass", "dirt", "gravel",
    "lakebed", "snow", "shoulder", "blastpad", "smooth",
}
_LAYER_GROUPS = {
    "none", "terrain", "beaches", "shoulders", "taxiways", "runways",
    "markings", "airports", "roads", "objects", "light_objects", "cars",
}


# ---------------------------------------------------------------------------
# Public result structures
# ---------------------------------------------------------------------------

@dataclass
class MaterialSpec:
    """Static material/appearance state for one batch of triangles."""

    index: int
    base_texture: Optional[str] = None
    lit_texture: Optional[str] = None
    normal_texture: Optional[str] = None
    gloss_texture: Optional[str] = None
    # 0.12.0 (DESIGN-0.12 §5.4): the three TEXTURE_MAP usages are
    # separate slots — 0.11.0 merged material_gloss + gloss into one
    # ``gloss_texture`` and lost one of them.  ``map_normal_texture``
    # is the TEXTURE_MAP normal usage (TEXTURE_NORMAL stays in
    # ``normal_texture``); the two conflict on export (XP2B errors),
    # so the importer prefers the TEXTURE_MAP form.
    map_normal_texture: Optional[str] = None
    material_gloss_texture: Optional[str] = None
    # 0.12.0 (DESIGN-0.12 §5.1/§5.3/§5.5): per-batch HUD state,
    # trailing cockpit luminance (XP12), and the full
    # ATTR_cockpit_device parameters (name, bus bitfield, lighting
    # channel, auto_adjust, optional luminance).  ``cockpit_device``
    # is None unless an ATTR_cockpit_device line set it.
    hud_glass: bool = False
    # 0.14.1 (FIX-B): legacy ATTR_cockpit_hud (the F-14's HUD quad).
    # Stock XPlane2Blender declares the attribute but never sets it,
    # so the re-export drops it; the importer keeps it on the
    # material (xplane_cockpit_hud) and the P13 patch hook restores
    # it at export time.  Like hud_glass it joins the bucket key.
    cockpit_hud: bool = False
    cockpit_luminance: Optional[int] = None
    cockpit_device: Optional[Tuple[str, int, int, bool, Optional[int]]] = None
    diffuse: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    emission: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    shiny: float = 0.0
    # 0.14.2: ATTR_shiny_rat explicitly set for this batch (see _State).
    shiny_set: bool = False
    specular: float = 0.0
    cull: bool = True
    blend_mode: str = "blend"  # blend | glass | no_blend | shadow
    alpha_cutoff: float = 0.5
    cockpit_mode: Optional[str] = None  # cockpit | region | lit_only
    cockpit_region: Optional[int] = None  # from ATTR_cockpit_region <n>, if given
    metalness: bool = False
    # 0.10.0: the batch was emitted while ATTR_draw_disable was in
    # effect.  The importer marks such a material no-draw so the
    # re-export writes ATTR_draw_disable again (hidden click-spots stay
    # hidden in the sim; see DESIGN-0.10 §1).
    draw_disabled: bool = False
    # 0.10.0: the batch was emitted while ATTR_solid_camera was in
    # effect (camera collision).  The importer sets mat.xplane
    # .solid_camera so the re-export writes it back (DESIGN-0.10 §2.2).
    solid_camera: bool = False
    # 0.11.0 (DESIGN-0.11 A2/A3/A4/A5/A11): per-batch state for the
    # remaining material attributes.  ``hard_surface`` is None for
    # no-hard (ATTR_no_hard); ``shade`` is "flat" or "smooth"
    # (default "smooth", the X-Plane default).
    hard_surface: Optional[str] = None
    hard_deck: bool = False
    poly_os: int = 0
    shadow_local: bool = True
    draped: bool = False
    shade: str = "smooth"

    @property
    def is_dynamic_panel(self) -> bool:
        """True if X-Plane replaces the albedo with the live panel texture."""
        return self.cockpit_mode in ("cockpit", "region")


@dataclass
class LODInfo:
    near: float
    far: float


@dataclass
class VisibilityRule:
    """One ANIM_hide / ANIM_show condition inside an animation block.

    ``kind`` is ``"hide"`` or ``"show"``; the part is visible when the
    dataref value is inside ``[v1, v2]`` (show) or outside it (hide).
    ``dataref`` is ``""`` when the line carries no dataref (e.g. Laminar's
    ``ANIM_hide 0 0 #hide_ever``). ``loop`` is the ANIM_keyframe_loop value
    attached to this rule (0.0 = no loop line).
    """

    kind: str
    v1: float = 0.0
    v2: float = 0.0
    dataref: str = ""
    loop: float = 0.0


@dataclass
class Manipulator:
    """One ATTR_manip_* manipulator plus its companion lines (0.7.0).

    ``type`` is the OBJ keyword suffix (e.g. ``"drag_xy"``,
    ``"drag_axis"``, ``"command"``); ``params`` holds the raw tokens after
    the keyword (numbers as float, the rest as str — tooltip is the trailing
    words, mapped per type by the Blender side). ``detented`` is set by
    ATTR_axis_detented; ``detent_ranges`` / ``keyframes`` / ``wheel_delta``
    come from ATTR_axis_detent_range / ATTR_manip_keyframe /
    ATTR_manip_wheel lines belonging to this manipulator. ``verbatim`` is
    True when the manipulator has no typed XPlane2Blender equivalent
    (``ATTR_manip_device`` or an unrecognised type) and must be carried
    verbatim as custom attributes instead of typed ``manip`` fields.
    """

    type: str
    params: Tuple[object, ...] = ()
    detented: bool = False
    detent_axis: Optional[Tuple[float, ...]] = None
    detent_ranges: List[Tuple[float, float, float]] = field(default_factory=list)
    keyframes: List[Tuple[float, float]] = field(default_factory=list)
    wheel_delta: Optional[float] = None
    verbatim: bool = False
    # 0.12.0 (DESIGN-0.12 §0.3): which LOD this manipulator belongs to
    # (its triangles carry the LOD; the record itself is state).
    lod: int = 0
    # The manipulator's own line plus its companion lines, in file order,
    # as written (used only by the verbatim carry: the Blender side writes
    # them back as custom attributes when there is no typed equivalent).
    raw_lines: List[str] = field(default_factory=list)


@dataclass
class LineCommand:
    """One LINES command (0.12.0, DESIGN-0.12 §2.3).

    ``offset``/``count`` index the SHARED index table (the same table
    TRIS reads); the entries are indices into the VLINE table.
    ``node`` is the anim-node index that owned the line, ``mat_index``
    the MaterialSpec active at that point, ``lod`` the LOD it belongs
    to.  ``count`` must be a multiple of 2 (pairs of vertices = one
    segment each); the parser warns and drops the odd trailing index.

    ``vertex_indices`` snapshots the VLINE-table entries the command
    reads (``indices[offset:offset+count]``) — the shared table itself
    is not kept on the record (a 2.5M-triangle file has a ~7.7M-entry
    table), so the Blender side and the tests resolve segments from
    this snapshot.
    """

    offset: int
    count: int
    node: int = 0
    mat_index: int = -1
    lod: int = 0
    vertex_indices: Tuple[int, ...] = ()
    # Manipulator in effect at the LINES line (-1 = none), so the
    # Blender side can apply it to the line mesh (XP2B's leaf check
    # and manip writer run for line meshes too).
    manip_index: int = -1


@dataclass
class LandingGear:
    """One ATTR_landing_gear line (0.12.0, DESIGN-0.12 §3).

    The sim-side meaning of ``gear_index`` / ``wheel_index`` is
    UNDOCUMENTED (spec gives syntax + one sentence only; no Laminar
    doc, forum post or stock file defines them) — this record is a
    faithful text roundtrip (wheel Empty in Blender), not a proven
    sim behaviour.  ``position`` is the raw X-Plane-space position;
    ``world_position_blender`` the rest-pose world position in Blender
    coordinates (same computation as LightRecord); ``direction`` is
    the (phi, theta, psi) angles in degrees as written; ``node`` the
    anim-node index that owned the line; ``lod`` the LOD it belongs to.
    """

    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    gear_index: int = 0
    wheel_index: int = 0
    world_position_blender: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    node: int = 0
    lod: int = 0


@dataclass
class LightRecord:
    """One LIGHT_* line, or one VLIGHT table row (0.7.0).

    ``kind`` is ``"param"``, ``"named"``, ``"custom"``, ``"spill_custom"``
    or ``"vlight"``. ``position`` is the raw X-Plane-space position from
    the line; ``world_position_blender`` is the rest-pose world position
    in Blender coordinates (matrix stack applied, axes converted).
    ``params`` is the verbatim parameter text after the position (empty
    for LIGHT_NAMED). ``color`` is set for VLIGHT rows only. ``node`` is
    the anim-node index that owns the light (resolved to the keyed node
    of an enclosing begin/end block when ``pending`` was set).
    ``static_orientation`` (0.11.0, A13 recognition) is the Blender-space
    rotation matrix of an enclosing rotation-only static-node chain that
    owns no triangle batch and exactly one light — XP2B autocorrect
    orientation, folded into the light instead of re-emitted as a static
    ANIM_rotate. None when the light has no such chain.
    """

    kind: str
    name: str = ""
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    world_position_blender: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    params: str = ""
    color: Optional[Tuple[float, float, float]] = None
    node: int = 0
    # 0.12.0 (DESIGN-0.12 §0.3): which LOD this record belongs to
    # (0-based index into ParsedObj.lods).
    lod: int = 0
    pending: bool = False
    static_orientation: Optional[Tuple[float, ...]] = None
    # 0.13.0: 1-based source line of the LIGHT_* line (0 for VLIGHT
    # table rows, which have no line of their own) — the LIGHT_PARAM
    # short-list warning names the file AND the line.
    line_no: int = 0
    # 0.14.1 (Fix A): True when any LIGHT_PARAM parameter token carried
    # an XP12 photometric "cd" suffix (e.g. ``765000cd``).  The suffix
    # is kept verbatim in ``params``; the Blender side writes it back
    # through the P13 patch hook, or strips it (0.14.0 fallback) when
    # that hook is not active.
    photometric_cd: bool = False


@dataclass
class LightLevel:
    """One ATTR_light_level state (0.7.0): v1, v2, dataref, optional
    X-Plane 12 photometric brightness (5th token)."""

    v1: float = 0.0
    v2: float = 0.0
    dataref: str = ""
    brightness: Optional[float] = None


@dataclass
class Emitter:
    """One particle EMITTER line (0.8.1; direction + index in 0.10.0).

    Particle systems have no geometry: the file that carries them
    (``particles.obj``) has zero triangles.  Emitters are recorded so
    the importer can show where they are instead of failing the file:
    ``name`` is the effect name, ``position`` the raw X-Plane-space
    position from the line, ``world_position_blender`` the rest-pose
    world position in Blender coordinates (same computation as
    LightRecord), ``node`` the anim-node index that owned the line
    (0 = file root; only meaningful when parsed with
    ``collect_animations=True``).  The particle system itself is not
    imported — X-Plane particle effects (``.pss``) have no Blender
    equivalent; see ``ParsedObj.particle_system``.

    0.10.0: ``direction`` is the (psi, the, phi) angles in degrees
    (fields 5–7, default ``(0,0,0)``) and ``index`` the trailing field
    (``None`` when absent or invalid — never coerced to 0, which is a
    meaningful index).  Both roundtrip through XPlane2Blender's
    Particle Emitter Empty (DESIGN-0.10 §3).
    """

    name: str = ""
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    index: Optional[int] = None
    world_position_blender: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    node: int = 0
    # 0.12.0 (DESIGN-0.12 §0.3): which LOD this record belongs to.
    lod: int = 0


@dataclass
class Magnet:
    """One MAGNET line (0.10.0).

    A VR/xpad snap point: ``debug_name`` is the label, ``magnet_type``
    is ``xpad`` and/or ``flashlight`` (``|``-joined when both),
    ``position`` the raw X-Plane-space position from the line,
    ``direction`` the (phi, theta, psi) angles in degrees,
    ``world_position_blender`` the rest-pose world position in Blender
    coordinates (same computation as LightRecord — real lines sit at
    local (0,0,0) inside ANIM_begin placement blocks, so the effective
    position is the carrier pivot), ``node`` the anim-node index that
    owned the line (0 = file root; only meaningful when parsed with
    ``collect_animations=True``).
    """

    debug_name: str = ""
    magnet_type: str = ""
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    world_position_blender: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    node: int = 0
    # 0.12.0 (DESIGN-0.12 §0.3): which LOD this record belongs to.
    lod: int = 0


@dataclass
class AnimNode:
    """One transform-node of the OBJ8 animation tree (used by beta import).

    Geometry emitted while the node is the current tip is stored raw (local
    OBJ coordinates) and parented under this node in Blender.  ``kind`` is one
    of ``root``, ``static`` (constant local matrix), ``keyed_trans``,
    ``keyed_rot`` or ``visibility`` (an ANIM_hide/ANIM_show carrier: no
    transform, no Action — it only carries show/hide datarefs, see
    ``visibility``).  Translation/axis/keys are kept in X-Plane coordinates;
    ``rest_dataref_value``/``rest_scalar``/``rest_translation`` hold the pose
    used as the Blender defaults (dataref 0, or gear datarefs on the ground
    in the parked mode; with ``native_rest=True`` always dataref 0;
    ``static`` nodes carry their matrix and optional constant ``keys``).
    ``loop`` is the ANIM_keyframe_loop value for keyed nodes (0.0 = none).
    ``tri_count`` is the number of triangles emitted directly under the
    node (0.11.0, A13 recognition: a static-rotate chain that owns no
    triangle batch is orientation, not an animated node).
    """

    kind: str
    parent: Optional[int] = None
    static_matrix: Optional[Tuple[float, ...]] = None
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    angle: float = 0.0
    dataref: str = ""
    keys: List[Tuple[float, Tuple[float, ...]]] = field(default_factory=list)
    rest_dataref_value: float = 0.0
    rest_scalar: float = 0.0
    rest_translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    loop: float = 0.0
    visibility: List[VisibilityRule] = field(default_factory=list)
    tri_count: int = 0
    # 0.12.0 (DESIGN-0.12 §0.3): which LOD this node was created in
    # (0-based index into ParsedObj.lods).
    lod: int = 0


@dataclass
class ParsedObj:
    path: str
    version: int
    header_letter: str
    encoding: str
    vertex_count: int = 0
    index_count: int = 0
    triangle_count: int = 0
    emitted_triangles: int = 0
    skipped_lod_triangles: int = 0
    skipped_hidden_triangles: int = 0
    # 0.10.0: draw-disabled (ATTR_draw_disable) triangles that WERE
    # emitted — ``emitted_hidden_triangles`` is all of them,
    # ``hidden_manip_triangles`` the subset carrying a manipulator
    # (click-spots, imported as no-draw so the manipulator survives).
    # Visible triangles = emitted - emitted_hidden; total hidden
    # triangles = skipped_hidden + emitted_hidden.
    emitted_hidden_triangles: int = 0
    hidden_manip_triangles: int = 0
    skipped_degenerate_triangles: int = 0
    skipped_invalid_triangles: int = 0
    # Keyframed animation blocks found in the main LOD and how many of them
    # were evaluated (0 when keyframes are left in the modelled pose).
    keyframe_blocks: int = 0
    evaluated_keyframe_blocks: int = 0
    # Subset of evaluated blocks posed at a known ground-rest dataref value
    # (gear down, gear doors open, oleo partly compressed) in default mode.
    ground_keyframe_blocks: int = 0
    # Animation tree (only filled when parse_xplane_obj(collect_animations=True)).
    # ``anim_nodes[0]`` is the identity root; ``anim_tri_nodes`` holds one node
    # index per emitted triangle; positions/normals then contain raw local
    # OBJ coordinates (Blender axes) instead of the flattened rest pose.
    anim_nodes: List[AnimNode] = field(default_factory=list)
    anim_tri_nodes: array = field(default_factory=lambda: array("I"))
    # 0.12.0 (B1): one LOD index per emitted triangle, parallel to
    # anim_tri_nodes / manip_tri / light_level_tri.
    lod_tri: array = field(default_factory=lambda: array("i"))
    collect_animations: bool = False
    # 0.7.0 features.  ``manip_tri`` / ``light_level_tri`` hold one index
    # per emitted triangle (index into ``manipulators`` / ``light_levels``,
    # -1 = none), in both static and rig mode.  ``lights`` are recorded in
    # both modes too; only rig mode turns them into Blender objects.
    manipulators: List[Manipulator] = field(default_factory=list)
    manip_tri: array = field(default_factory=lambda: array("i"))
    lights: List[LightRecord] = field(default_factory=list)
    lights_table: Optional[Tuple[int, int]] = None
    lights_skipped_empty_params: int = 0
    light_levels: List[LightLevel] = field(default_factory=list)
    light_level_tri: array = field(default_factory=lambda: array("i"))
    # Particle emitters (0.8.1): recorded, never geometry.  ``particle_system``
    # is the PARTICLE_SYSTEM filename ("" when the file has none).
    emitters: List[Emitter] = field(default_factory=list)
    particle_system: str = ""
    # VR/xpad snap points (0.10.0): recorded like emitters.
    magnets: List[Magnet] = field(default_factory=list)
    # 0.11.0 header state (DESIGN-0.11 A6/A7/A8): layer groups, TILTED,
    # and the raw COCKPIT_REGION rectangles (left, bottom, right, top)
    # in file order (at most 4).  ``layer_group`` is (group, offset)
    # with group lowercase as XP2B writes it ("runways", ...).
    layer_group: Optional[Tuple[str, int]] = None
    layer_group_draped: Optional[Tuple[str, int]] = None
    tilted: bool = False
    cockpit_regions: List[Tuple[int, int, int, int]] = field(default_factory=list)
    is_cockpit: bool = False
    # Which file signals set ``is_cockpit`` (0.8.0, for auto-identification):
    # "ATTR_cockpit", "ATTR_cockpit_region", "ATTR_cockpit_lit_only",
    # "ATTR_cockpit_device", "GLOBAL_cockpit_lit", "manipulator" — each
    # listed once, in file order.  Lets the detector tell a
    # GLOBAL_cockpit_lit-only file (e.g. Cessna gear.obj) from one with
    # hard cockpit content.
    cockpit_sources: List[str] = field(default_factory=list)
    cockpit_device_lines: int = 0
    # 0.12.0 header state (DESIGN-0.12 §4/§5/§8).  All of these are
    # file-global (header directives) — they never vary per LOD.
    # ``decal_libs``: DECAL_LIB paths in file order (max 2);
    # ``decal_verbatim_lines``: inline DECAL_PARAMS* / NORMAL_DECAL_*
    # lines, parsed + warned, NOT re-exported in 0.12.0 (§4.4).
    decal_libs: List[str] = field(default_factory=list)
    decal_verbatim_lines: List[str] = field(default_factory=list)
    # Rain / thermal / wiper (C2): lists keep file order (1st line =
    # 1st slot).  ``thermal_sources`` is the 1200 form (temp dataref,
    # toggle dataref); ``thermal_sources2`` the 12.1 form (heat
    # dataref, on/off dataref).
    rain_scale: Optional[float] = None
    rain_friction: Optional[str] = None
    thermal_texture: Optional[str] = None
    thermal_sources: List[Tuple[str, str]] = field(default_factory=list)
    thermal_sources2: List[Tuple[str, str]] = field(default_factory=list)
    wiper_texture: Optional[str] = None
    wipers: List[Tuple[str, float, float, float]] = field(default_factory=list)
    # GLOBAL_luminance (C3, in nits; accepts the spec's
    # GLOBAL_luminence typo spelling too).
    global_luminance: Optional[int] = None
    # LOAD_CENTER (C6): the 4-token .pol form, or None + raw fallback.
    load_center: Optional[Tuple[float, float, float, float]] = None
    load_center_raw: Optional[str] = None
    # Slope / require / tint (D1/D2).
    slope_limit: Optional[Tuple[float, float, float, float]] = None
    require_surface: Optional[str] = None  # "wet" | "dry"
    global_tint: Optional[Tuple[float, float]] = None
    # smoke_* lines seen (D3): parsed, counted, warned, dropped —
    # deprecated and inoperative since XP 12.1.0.
    smoke_lines: int = 0
    # Texture conflict flags (C4): TEXTURE_NORMAL vs any TEXTURE_MAP.
    has_texture_normal: bool = False
    has_texture_map: bool = False
    # 0.12.0 LOD state (B1): ``lod_draped`` is ATTR_LOD_draped
    # (0 = absent); ``lods_skipped`` counts ATTR_LOD lines beyond
    # the 4 XP2B buckets (warned, geometry counted as skipped).
    lod_draped: float = 0.0
    lods_skipped: int = 0
    # Line geometry (B2): VLINE table (Blender-space position + RGB)
    # and LINES commands into the shared index table.
    line_vertices: List[Tuple[float, float, float, float, float, float]] = field(default_factory=list)
    line_commands: List[LineCommand] = field(default_factory=list)
    # Landing gear (B3): faithful text roundtrip; semantics unproven.
    landing_gears: List[LandingGear] = field(default_factory=list)
    # Honest counters for the 0.7.0 features (also counted in static mode,
    # where they are parsed but not turned into Blender data).
    visibility_lines: int = 0
    loop_lines: int = 0
    loop_lines_unattached: int = 0
    manipulator_lines: int = 0
    light_lines: int = 0
    material_specs: List[MaterialSpec] = field(default_factory=list)
    lods: List[LODInfo] = field(default_factory=list)
    # Flat buffers, 3 corners per triangle.
    # positions: 9 floats/triangle, normals: 9 floats/triangle, uvs: 6 floats/triangle
    positions: array = field(default_factory=lambda: array("f"))
    normals: array = field(default_factory=lambda: array("f"))
    uvs: array = field(default_factory=lambda: array("f"))
    face_materials: array = field(default_factory=lambda: array("I"))
    ignored_commands: Dict[str, int] = field(default_factory=dict)
    unknown_commands: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def bounds(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        if not self.positions:
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        xs = self.positions[0::3]
        ys = self.positions[1::3]
        zs = self.positions[2::3]
        return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))

    def as_dict(self) -> dict:
        lo, hi = self.bounds
        return {
            "path": self.path,
            "version": self.version,
            "header": self.header_letter,
            "encoding": self.encoding,
            "vertex_count": self.vertex_count,
            "index_count": self.index_count,
            "triangle_count": self.triangle_count,
            "emitted_triangles": self.emitted_triangles,
            "skipped_lod_triangles": self.skipped_lod_triangles,
            "skipped_hidden_triangles": self.skipped_hidden_triangles,
            "emitted_hidden_triangles": self.emitted_hidden_triangles,
            "hidden_manip_triangles": self.hidden_manip_triangles,
            "skipped_degenerate_triangles": self.skipped_degenerate_triangles,
            "skipped_invalid_triangles": self.skipped_invalid_triangles,
            "keyframe_blocks": self.keyframe_blocks,
            "evaluated_keyframe_blocks": self.evaluated_keyframe_blocks,
            "ground_keyframe_blocks": self.ground_keyframe_blocks,
            "animation_nodes": len(self.anim_nodes),
            "animated_nodes": sum(1 for n in self.anim_nodes if n.kind in ("keyed_rot", "keyed_trans")),
            "visibility_nodes": sum(1 for n in self.anim_nodes if n.kind == "visibility"),
            "visibility_lines": self.visibility_lines,
            "loop_lines": self.loop_lines,
            "loop_lines_unattached": self.loop_lines_unattached,
            "manipulators": len(self.manipulators),
            "manipulator_lines": self.manipulator_lines,
            "lights": len(self.lights),
            "light_lines": self.light_lines,
            "lights_skipped_empty_params": self.lights_skipped_empty_params,
            "light_levels": len(self.light_levels),
            "emitters": len(self.emitters),
            "magnets": len(self.magnets),
            "particle_system": self.particle_system,
            "is_cockpit": self.is_cockpit,
            "cockpit_sources": list(self.cockpit_sources),
            "cockpit_device_lines": self.cockpit_device_lines,
            "materials": len(self.material_specs),
            "lods": [{"near": l.near, "far": l.far} for l in self.lods],
            "lod_draped": self.lod_draped,
            "lods_skipped": self.lods_skipped,
            "line_vertices": len(self.line_vertices),
            "line_commands": len(self.line_commands),
            "landing_gears": len(self.landing_gears),
            "decal_libs": list(self.decal_libs),
            "rain_scale": self.rain_scale,
            "rain_friction": self.rain_friction,
            "thermal_texture": self.thermal_texture,
            "thermal_sources": [list(s) for s in self.thermal_sources],
            "thermal_sources2": [list(s) for s in self.thermal_sources2],
            "wiper_texture": self.wiper_texture,
            "wipers": [list(w) for w in self.wipers],
            "global_luminance": self.global_luminance,
            "load_center": (list(self.load_center)
                            if self.load_center else None),
            "slope_limit": (list(self.slope_limit)
                            if self.slope_limit else None),
            "require_surface": self.require_surface,
            "global_tint": (list(self.global_tint)
                            if self.global_tint else None),
            "smoke_lines": self.smoke_lines,
            "layer_group": list(self.layer_group) if self.layer_group else None,
            "layer_group_draped": (list(self.layer_group_draped)
                                   if self.layer_group_draped else None),
            "tilted": self.tilted,
            "cockpit_regions": [list(r) for r in self.cockpit_regions],
            "bounds_min": list(lo),
            "bounds_max": list(hi),
            "warnings": list(self.warnings),
            "unknown_commands": dict(self.unknown_commands),
            "ignored_commands": dict(self.ignored_commands),
        }


# ---------------------------------------------------------------------------
# Command classification
# ---------------------------------------------------------------------------

_IGNORED_EXACT = {
    "ATTR_reset",  # handled separately
    "POINT_COUNTS",
    "LIGHTS",
    "PARTICLE_SYSTEM",
}
_IGNORED_PREFIXES = (
    "ANIM_",
    "LIGHT_",
    "ATTR_manip_",
    "ATTR_axis_",
    "ATTR_light_level",
    "GLOBAL_",
    "WEATHER",
    "RAIN_",
    "SLOPE_LIMIT",
    "REQUIRE_",
    "WIPER_",
    "THERMAL_",
    "smoke_",
)


def _is_known_ignored(keyword: str) -> bool:
    return keyword in _IGNORED_EXACT or keyword.startswith(_IGNORED_PREFIXES)


# ---------------------------------------------------------------------------
# Texture path helpers (shared by tests; bpy side resolves actual files)
# ---------------------------------------------------------------------------

def normalize_texture_path(name: str) -> Optional[str]:
    if not name:
        return None
    name = name.strip().strip('"')
    if not name:
        return None
    return name.replace("\\", "/")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class _State:
    __slots__ = (
        "diffuse", "emission", "shiny", "shiny_set", "cull", "blend_on", "alpha_cutoff",
        "cockpit_mode", "cockpit_region", "shadow_blend", "solid_camera",
        "hard_surface", "hard_deck", "poly_os", "shadow_local", "draped",
        "shade", "hud_glass", "cockpit_hud", "cockpit_luminance", "cockpit_device",
    )

    def __init__(self, blend_on: bool, alpha_cutoff: float = 0.5):
        self.diffuse = (1.0, 1.0, 1.0)
        self.emission = (0.0, 0.0, 0.0)
        self.shiny = 0.0
        # 0.14.2: whether ATTR_shiny_rat was explicitly set for the
        # current batch.  A batch with an explicit 0 is matte even
        # under a nonzero GLOBAL_specular (per-batch state overrides
        # the file-global default); a batch that never set it reads
        # the global.  The float alone cannot tell the two apart.
        self.shiny_set = False
        self.cull = True
        self.blend_on = blend_on
        self.alpha_cutoff = alpha_cutoff
        self.cockpit_mode = None
        self.cockpit_region = None
        self.shadow_blend = False
        # 0.10.0: ATTR_solid_camera state (camera collision).  Default
        # False — X-Plane's default is no-solid-camera, and the
        # exporter's state machine starts with ATTR_no_solid_camera.
        # Like cull/texture state, ATTR_reset does not touch it.
        self.solid_camera = False
        # 0.11.0 (DESIGN-0.11 A2/A3/A4/A5/A11): remaining per-batch
        # material state.  Defaults are the X-Plane defaults (no hard
        # surface, poly_os 0, shadows on, not draped, smooth shading);
        # ATTR_reset does not touch any of them.
        self.hard_surface = None
        self.hard_deck = False
        self.poly_os = 0
        self.shadow_local = True
        self.draped = False
        self.shade = "smooth"
        # 0.12.0 (DESIGN-0.12 §5.1/§5.3/§5.5): per-batch HUD state,
        # trailing cockpit luminance, and the full cockpit-device
        # parameters (None unless ATTR_cockpit_device set them).
        # ATTR_reset does not touch any of them.
        self.hud_glass = False
        # 0.14.1 (FIX-B): legacy ATTR_cockpit_hud (per-batch, like
        # hud_glass; ATTR_reset does not touch it).
        self.cockpit_hud = False
        self.cockpit_luminance = None
        self.cockpit_device = None

    def reset_material(self):
        # ATTR_reset restores the default lighting model only.  Texture, blend,
        # cull and cockpit state are separate state categories.
        self.diffuse = (1.0, 1.0, 1.0)
        self.emission = (0.0, 0.0, 0.0)
        self.shiny = 0.0
        self.shiny_set = False


def _keys_value_at(keys: List[Tuple[float, Tuple[float, ...]]], value: float) -> Tuple[float, ...]:
    """Evaluate a keyframe table at ``value`` with X-Plane extrapolation.

    Between two keys the value is interpolated linearly.  Outside the keyed
    range X-Plane extrapolates using the two nearest extreme keys.
    """
    if not keys:
        return ()
    if len(keys) == 1:
        return keys[0][1]
    # Keys are expected in ascending dataref order; make it robust anyway.
    ordered = sorted(keys, key=lambda item: item[0])
    if value <= ordered[0][0]:
        k0, k1 = ordered[0], ordered[1]
    elif value >= ordered[-1][0]:
        k0, k1 = ordered[-2], ordered[-1]
    else:
        k0 = k1 = ordered[0]
        for idx in range(len(ordered) - 1):
            a, b = ordered[idx], ordered[idx + 1]
            if a[0] <= value <= b[0]:
                k0, k1 = a, b
                break
    v0, v1 = k0[0], k1[0]
    if abs(v1 - v0) <= 1e-12:
        return k0[1]
    t = (value - v0) / (v1 - v0)
    return tuple(a + (b - a) * t for a, b in zip(k0[1], k1[1]))


def _keys_value_at_zero(keys: List[Tuple[float, Tuple[float, ...]]]) -> Tuple[float, ...]:
    """Backwards-compatible helper: evaluate a keyframe table at dataref 0."""
    return _keys_value_at(keys, 0.0)


def _range_value_at(r1: float, r2: float, v1: float, v2: float, value: float) -> float:
    """Linear calibration of r1..r2 over dataref range v1..v2 at ``value``."""
    if abs(v2 - v1) <= 1e-12:
        return r1
    t = (value - v1) / (v2 - v1)
    return r1 + (r2 - r1) * t


# Fraction of the keyed travel used for the parked (weight-on-wheels) oleo
# compression of third-party ``gear_<n>_def`` datarefs.  0 = fully extended
# ("esticado"), 1 = full travel; half travel looks like a loaded aircraft.
GEAR_REST_COMPRESSION_FRACTION = 0.5

def _gear_ground_dataref_value(dataref: Optional[str], keys) -> Optional[float]:
    """Return the parked / on-ground dataref value for gear blocks, or None.

    Keyed blocks are otherwise evaluated at dataref 0, which for many exporters
    means gear doors closed while the gear is down and the oleo shock strut
    fully extended.  Recognised datarefs:

    * ``sim/flightmodel2/gear/deploy_ratio[n]`` -> 1 (gear down);
      ``tire_rotation_angle_deg[n]`` -> 0 (wheels stopped);
      ``tire_steer_actual_deg[n]`` -> 0 (nose wheel straight).
    * Third-party plugin gear datarefs such as AirfoilLabs' King Air
      ``.../gear_1_dep``, ``.../gear_1_door`` -> 1 (gear down, doors open);
      ``.../gear_1_def`` (deflection) -> ``GEAR_REST_COMPRESSION_FRACTION`` of
      the keyed travel, so the aircraft sits on compressed gear.
    """
    if not dataref:
        return None
    leaf = dataref.rsplit("/", 1)[-1]
    if leaf.startswith("deploy_ratio["):
        return 1.0
    if leaf.startswith("tire_rotation_angle_deg["):
        return 0.0
    if leaf.startswith("tire_steer_actual_deg["):
        return 0.0
    tail = leaf.lower()
    if tail.startswith("gear_") and len(tail) > 5 and tail[5].isdigit():
        rest = tail[5:].lstrip("0123456789").lstrip("_")
        if rest in ("dep", "deploy", "deployed", "door", "doors"):
            return 1.0
        if rest in ("def", "defl", "deflect", "deflection",
                    "compress", "compression", "sag"):
            ordered = sorted(keys, key=lambda item: item[0])
            lo, hi = ordered[0][0], ordered[-1][0]
            if hi > lo:
                return lo + (hi - lo) * GEAR_REST_COMPRESSION_FRACTION
            return lo
    return None


def _rest_dataref_value(dataref: Optional[str], keys, *, native: bool = False) -> Tuple[Optional[float], bool]:
    """Return ``(dataref value, is_ground_pose)`` for the parked default pose.

    With ``native=True`` (animation-rig mode since 0.6.0) no ground-pose
    correction is applied: every keyed block is evaluated at dataref 0,
    exactly as the OBJ8 file stores it, so a landing gear imports in its
    modelled (dataref 0) pose instead of being forced down / compressed.

    Gear datarefs (standard or third-party) follow
    ``_gear_ground_dataref_value`` and are counted as ground-pose blocks.
    Every other keyed block follows the OBJ8 semantics: the geometry is
    stored in the dataref-zero frame, so the rest pose is the key curve
    evaluated at dataref value ``0``.  Exporters such as XPlane2Blender put
    the part's whole mounting orientation and pivot translation inside the
    keyed blocks (Gulfstream 650 spoilers/flaps/ailerons have -26 deg bias
    keys at dataref 0; FlightFactor 777 slats have keyed -156/-90 deg
    retraction keys at dataref 0); leaving those blocks unapplied twists
    the surfaces or leaves slats half open.  Third-party datarefs such as
    ``KA350/...`` or ``1-sim/...`` are also expected to start at 0.
    """
    if native:
        return 0.0, False
    ground = _gear_ground_dataref_value(dataref, keys)
    if ground is not None:
        return ground, True
    return 0.0, False


def _keys_are_animated(keys: List[Tuple[float, Tuple[float, ...]]]) -> bool:
    """True when a keyed block really moves with its dataref.

    Requires at least two distinct dataref values *and* at least two
    different output tuples; blocks whose output never changes are folded
    into static transforms by the Blender rig builder (and by the static
    parser through the rest-value evaluation).
    """
    if len(keys) < 2:
        return False
    ordered = sorted(keys, key=lambda item: item[0])
    vals = [item[0] for item in ordered]
    if vals[-1] <= vals[0]:
        return False
    first = ordered[0][1]
    for _, out in ordered[1:]:
        if len(out) != len(first):
            return True
        if any(abs(a - b) > 1e-12 for a, b in zip(out, first)):
            return True
    return False


# X-Plane (x right, y up, z back) -> Blender (x right, y forward, z up).
_XP_TO_BLENDER = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, -1.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)
_BLENDER_TO_XP = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, -1.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def mat_to_blender(m: Sequence[float]) -> Tuple[float, ...]:
    """Express an X-Plane-space rigid transform in Blender local space.

    Both geometry and transforms use C: (x, y, z) -> (x, -z, y), so a local
    X-Plane matrix ``S`` becomes ``C @ S @ C^-1``.  The result maps Blender
    model coordinates (already C-converted) to Blender local coordinates.
    """
    return mat_mul(_XP_TO_BLENDER, mat_mul(m, _BLENDER_TO_XP))


def parse_xplane_obj(
    path: str,
    *,
    include_hidden: bool = False,
    preserve_clickspots: bool = True,
    apply_animation_pose: bool = True,
    animation_value: Optional[float] = None,
    collect_animations: bool = False,
    native_rest: bool = False,
    progress: Optional[object] = None,
) -> ParsedObj:
    """Parse an X-Plane OBJ8 file.

    Parameters
    ----------
    path:
        File to read.
    include_hidden:
        Include geometry in the ATTR_draw_disable state.
    preserve_clickspots:
        Keep hidden manipulators for roundtrip unless importing only visible meshes.
    apply_animation_pose:
        Apply the static ANIM_trans/ANIM_rotate placement transforms (the
        constant transforms that XPlane2Blender emits around animated parts,
        including the short ``ANIM_trans x y z`` / ``ANIM_rotate x y z r``
        forms without dataref).  With ``False`` every part is left in its raw
        OBJ coordinates, which is only useful for debugging.
    animation_value:
        ``None`` (default) gives the parked static pose: static
        ANIM_trans/ANIM_rotate transforms are applied, keyframed blocks
        (``ANIM_rotate_begin``/``_key``/``_end`` and ``ANIM_trans_begin``/
        ``_key``/``_end``) are evaluated at dataref 0, and gear datarefs are
        posed on the ground (gear down, doors open, oleo compressed).  Pass a
        float (for example ``0.0`` for gear up / control surfaces neutral, or
        ``1.0`` for fully deployed) to evaluate every keyframed block at that
        dataref value without the gear ground override.  Keyed transforms are
        inserted at the position of their ``ANIM_*_begin`` command in the file
        order.  ANIM_hide/ANIM_show are visibility conditions: in rig mode
        (``collect_animations``) they become ``visibility`` anim nodes (see
        ``AnimNode``); in static mode they are parsed, counted in
        ``visibility_lines`` and otherwise ignored.  ANIM_keyframe_loop is
        kept on the keyed node / visibility rule it belongs to (0.7.0).
        ATTR_manip_*, LIGHT_* and ATTR_light_level are parsed into
        ``manipulators`` / ``lights`` / ``light_levels`` (0.7.0).
    collect_animations:
        Beta animation-rig mode.  Instead of flattening transforms into
        ``positions``/``normals``, build ``anim_nodes`` (a tree of static
        and keyed transform nodes) and ``anim_tri_nodes`` (one node index
        per emitted triangle); geometry buffers then hold raw local OBJ
        coordinates in Blender axes.  Keyed nodes keep their full keyframe
        tables so the Blender side can create Actions.  Constant keyed
        blocks and static placement commands become ``static`` nodes.
        This mode is independent of ``apply_animation_pose`` and
        ``animation_value``: the animation tree is always collected so the
        caller can build the rig from it.
    native_rest:
        Only meaningful with ``collect_animations``.  With ``True`` the rig
        rest pose is native: every keyed block is evaluated at dataref 0
        with no gear ground-pose correction, so the imported rig matches
        the OBJ file as written.  The default (``False``) keeps the parked
        pose for backwards compatibility.
    progress:
        Optional callable ``progress(lines_done, total_lines)`` (0.8.1),
        called roughly every 50,000 lines and once at the end so a caller
        can keep a progress bar moving during a large file.
    """
    animated_mode = bool(collect_animations)

    def _rest_value(dataref, keys):
        return _rest_dataref_value(dataref, keys, native=bool(native_rest))
    path = os.path.abspath(path)
    with open(path, "rb") as handle:
        raw = handle.read()

    encoding = "utf-8-sig"
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        encoding = "latin-1"
        text = raw.decode("latin-1")
    del raw

    lines = text.splitlines()
    header_letter = ""
    version = 0
    header_at = 0
    for i in range(min(3, len(lines))):
        token = lines[i].strip().lstrip("\ufeff")
        if i == 0:
            header_letter = token.split()[0] if token.split() else ""
        elif i == 1:
            version = _as_int(token.split()[0] if token.split() else "0", 0)
        elif i == 2:
            header_at = i
    third = lines[2].strip().split()[0] if len(lines) > 2 and lines[2].strip() else ""
    if header_letter not in ("I", "A") or third != "OBJ" or version <= 0:
        raise XPlaneObjError(
            "This is not an X-Plane OBJ8 file. The first three lines must be "
            "'I' (or 'A'), a version number, and 'OBJ'. For a Wavefront OBJ, "
            "use File > Import > Wavefront (.obj) instead."
        )

    result = ParsedObj(path=path, version=version, header_letter=header_letter, encoding=encoding)
    result.warnings = []
    if animated_mode:
        result.collect_animations = True
        result.anim_nodes.append(AnimNode(kind="root", parent=None))
    anim_tip = 0
    anim_scope_stack: List[int] = []

    # ---- raw tables -----------------------------------------------------
    vts: List[Tuple[float, float, float, float, float, float, float, float]] = []
    indices: List[int] = []

    # ---- global properties ---------------------------------------------
    base_tex: Optional[str] = None
    lit_tex: Optional[str] = None
    normal_tex: Optional[str] = None
    gloss_tex: Optional[str] = None
    # 0.12.0 (DESIGN-0.12 §5.4): the three TEXTURE_MAP usages are
    # separate slots — ``map_normal_tex`` is TEXTURE_MAP normal,
    # ``material_gloss_tex`` is TEXTURE_MAP material_gloss.
    map_normal_tex: Optional[str] = None
    material_gloss_tex: Optional[str] = None
    glass_mode = False
    blend_default_on = True
    # 0.11.0 (T5): GLOBAL_no_shadow — header flag, no batch casts a
    # shadow (XP2B writes it instead of per-batch ATTR_no_shadow for
    # all-no-shadow scenery files).
    global_no_shadow = False
    cutoff_default = 0.5
    metalness = False

    # ---- command state --------------------------------------------------
    state = _State(blend_default_on, cutoff_default)
    matrix_stack: List[Tuple[float, ...]] = [IDENTITY]
    pending_rot = None  # (axis, keys, base_matrix)
    pending_trans = None  # (keys, base_matrix)
    # ANIM_keyframe_loop values waiting for their pending block to close.
    pending_rot_loop = 0.0
    pending_trans_loop = 0.0
    # ANIM_hide/show: one visibility node per ANIM_begin scope (parallel to
    # anim_scope_stack), plus the top-level one; last_vis_record is
    # (node index, rule index) for loop attribution.
    scope_vis: List[Optional[int]] = []
    top_vis: Optional[int] = None
    last_vis_record: Optional[Tuple[int, int]] = None
    last_keyed_node: Optional[int] = None
    last_line_was_visibility = False
    # Manipulators: attribute state, applies to following TRIS until replaced.
    active_manip: Optional[int] = None
    pending_detent_axis: Optional[Tuple[float, ...]] = None
    pending_detented: bool = False
    pending_detent_ranges: List[Tuple[float, float, float]] = []
    pending_keyframes: List[Tuple[float, float]] = []
    pending_wheel_delta: Optional[float] = None
    pending_raw_lines: List[str] = []
    # ATTR_light_level: per-batch state, applies to following TRIS.
    active_light_level: Optional[int] = None
    # Lights recorded while a keyed block is pending: resolved to the node's
    # index when the block closes (see ANIM_*_end handlers).
    lights_pending: List[int] = []
    # 0.14.1 (Fix A): count of LIGHT_PARAM intensity tokens whose XP12
    # photometric "cd" suffix was preserved verbatim in the record.
    cd_preserved = 0
    in_lod = False
    lod_index = 0  # 0 = pre-LOD geometry + first (nearest) LOD
    draw_enabled = [True]
    global_specular = [0.0]

    material_map: Dict[tuple, int] = {}
    material_specs: List[MaterialSpec] = []

    positions = result.positions
    normals = result.normals
    uvs = result.uvs
    face_materials = result.face_materials

    def post_multiply(matrix: Tuple[float, ...]):
        matrix_stack[-1] = mat_mul(matrix_stack[-1], matrix)

    def add_anim_node(kind: str, **kwargs) -> None:
        """Append a node under the current tip and make it the new tip."""
        nonlocal anim_tip
        # 0.12.0 (B1): every node is tagged with the LOD it was
        # created in (reset_for_lod starts a fresh tree per LOD).
        kwargs.setdefault("lod", lod_index)
        node = AnimNode(kind=kind, parent=anim_tip, **kwargs)
        result.anim_nodes.append(node)
        anim_tip = len(result.anim_nodes) - 1

    def add_static_anim_node(matrix: Tuple[float, ...], **kwargs) -> None:
        if matrix != IDENTITY:
            add_anim_node("static", static_matrix=matrix, **kwargs)

    def resolve_lights_pending(node_idx: Optional[int]):
        """Point lights recorded inside a just-closed keyed block at the
        node the block created (None = no node was created: they keep the
        parent tip, and their world position already includes the block's
        rest pose — see _matrix_for_light)."""
        for light_idx in lights_pending:
            record = result.lights[light_idx]
            record.pending = False
            if node_idx is not None:
                record.node = node_idx
        lights_pending.clear()

    def _matrix_for_light() -> Tuple[float, ...]:
        """Matrix-stack top with pending keyed blocks evaluated at rest.

        A LIGHT_* line inside an ANIM_*_begin/_end block is read before the
        block closes, so the stack does not yet carry the block's rest
        evaluation; insert it here (same mat_insert_after the _end handlers
        use) so the light's world position is the rest-pose position.
        """
        m = matrix_stack[-1]
        if pending_rot is not None:
            axis, dataref, keys, base = pending_rot
            if keys:
                if animation_value is not None:
                    angle = _keys_value_at(keys, animation_value)[0]
                else:
                    rest_value, _ = _rest_value(dataref, keys)
                    angle = _keys_value_at(keys, rest_value)[0]
                m = mat_insert_after(base, mat_rotation(axis, angle), m)
        if pending_trans is not None:
            dataref, keys, base = pending_trans
            if keys:
                if animation_value is not None:
                    values = _keys_value_at(keys, animation_value)
                else:
                    rest_value, _ = _rest_value(dataref, keys)
                    values = _keys_value_at(keys, rest_value)
                m = mat_insert_after(
                    base, mat_translation(values[0], values[1], values[2]), m)
        return m

    def _vline_blender(x: float, y: float, z: float) -> Tuple[float, float, float]:
        """Blender-space position of a VLINE table row.

        VLINE is table data (like VT): in rig mode it stays raw local
        (the Blender side applies the line command's node transform,
        exactly like triangles); in static mode the matrix stack at
        the VLINE line is applied, like the VT path's use_matrix.
        Pending keyed blocks do NOT apply — the table is read before
        any command block that could own it.
        """
        if animated_mode or not apply_animation_pose:
            return (x, -z, y)
        m = matrix_stack[-1]
        wx = m[0] * x + m[1] * y + m[2] * z + m[3]
        wy = m[4] * x + m[5] * y + m[6] * z + m[7]
        wz = m[8] * x + m[9] * y + m[10] * z + m[11]
        return (wx, -wz, wy)

    def _light_world_blender(x: float, y: float, z: float) -> Tuple[float, float, float]:
        """Rest-pose world position of an X-Plane-space point, in Blender axes."""
        m = _matrix_for_light()
        wx = m[0] * x + m[1] * y + m[2] * z + m[3]
        wy = m[4] * x + m[5] * y + m[6] * z + m[7]
        wz = m[8] * x + m[9] * y + m[10] * z + m[11]
        return (wx, -wz, wy)

    def reset_for_lod():
        nonlocal state, pending_rot, pending_trans, anim_tip
        nonlocal pending_rot_loop, pending_trans_loop
        nonlocal top_vis, last_vis_record, last_keyed_node
        nonlocal active_manip, pending_detent_axis, pending_detented
        nonlocal pending_detent_ranges
        nonlocal pending_keyframes, pending_wheel_delta, pending_raw_lines
        nonlocal active_light_level, lights_pending
        state = _State(blend_default_on, cutoff_default)
        matrix_stack.clear()
        matrix_stack.append(IDENTITY)
        pending_rot = None
        pending_trans = None
        pending_rot_loop = 0.0
        pending_trans_loop = 0.0
        draw_enabled[0] = True
        anim_tip = 0
        anim_scope_stack.clear()
        scope_vis.clear()
        top_vis = None
        last_vis_record = None
        last_keyed_node = None
        active_manip = None
        pending_detent_axis = None
        pending_detented = False
        pending_detent_ranges = []
        pending_keyframes = []
        pending_wheel_delta = None
        pending_raw_lines = []
        active_light_level = None
        lights_pending = []

    def current_blend_mode() -> str:
        if not state.blend_on:
            return "no_blend"
        if glass_mode:
            return "glass"
        if state.shadow_blend:
            return "shadow"
        return "blend"

    def attach_pending_companions():
        """Attach pending manipulator companions to the active manipulator.

        Companion lines (ATTR_axis_detented / ATTR_axis_detent_range /
        ATTR_manip_keyframe / ATTR_manip_wheel) are state, not records: they
        belong to the manipulator in effect when the next TRIS batch is
        emitted.  A new ATTR_manip_* line consumes them first (see the
        dispatch below), so companions written *before* the manip line
        (the C90B pattern) attach to that line, and companions written
        *after* it but before its TRIS (the order XPlane2Blender itself
        writes) attach here, to the still-active manipulator.
        """
        nonlocal pending_detent_axis, pending_detented, pending_detent_ranges
        nonlocal pending_keyframes, pending_wheel_delta, pending_raw_lines
        if active_manip is None:
            return
        manip = result.manipulators[active_manip]
        if pending_detent_axis is not None:
            manip.detented = True
            manip.detent_axis = pending_detent_axis
            pending_detent_axis = None
        if pending_detented:
            manip.detented = True
            pending_detented = False
        if pending_detent_ranges:
            manip.detent_ranges.extend(pending_detent_ranges)
            pending_detent_ranges = []
        if pending_keyframes:
            manip.keyframes.extend(pending_keyframes)
            pending_keyframes = []
        if pending_wheel_delta is not None:
            manip.wheel_delta = pending_wheel_delta
            pending_wheel_delta = None
        if pending_raw_lines:
            manip.raw_lines.extend(pending_raw_lines)
            pending_raw_lines = []

    # 0.8.1: vertex-table cache for the numpy emit_tris path (rebuilt
    # only when the table grows); [float64 (V, 8) array, len(vts)].
    _vt_np_cache: List[object] = [None, -1]  # [float64 (V, 8) array, len(vts)]

    def _emit_tris_numpy(start: int, end: int, mat_id: int, use_matrix: bool,
                         m12: Tuple[float, ...]) -> Tuple[int, int, int]:
        """Vectorised ``emit_tris`` body (numpy present, large batch).

        Must produce bit-identical buffers and counts to the pure-Python
        loop below: same winding swap, same matrix/axis conversion, same
        degenerate rules (coincident corners or face-normal length
        <= 1e-20), same zero-normal fallback (face normal when the vertex
        normal length is <= 1e-12), same float64-compute/float32-store
        rounding.  Any failure (overflow, memory) raises and the caller
        falls back to the pure-Python loop.
        """
        np = _np
        idx = np.array(indices[start:end], dtype=np.int64)
        ntri = len(idx) // 3
        idx = idx[:ntri * 3].reshape(ntri, 3)
        vt_count = len(vts)
        valid = ((idx >= 0).all(axis=1) & (idx < vt_count).all(axis=1))
        skipped_invalid = int(ntri - int(valid.sum()))
        if int(valid.sum()) == 0:
            return 0, 0, skipped_invalid
        idx = idx[valid]
        ntri = int(idx.shape[0])  # valid triangles only from here on
        # Vertex table as float64 (V, 8); rebuild only when it grew.
        vt_arr = _vt_np_cache[0]
        if vt_arr is None or _vt_np_cache[1] != len(vts):
            vt_arr = np.array(vts, dtype=np.float64)
            _vt_np_cache[0] = vt_arr
            _vt_np_cache[1] = len(vts)
        corners = vt_arr[idx][:, (0, 2, 1), :]  # winding swap (a, c, b)
        xp = corners[:, :, 0:3]
        xn = corners[:, :, 3:6]
        uv = corners[:, :, 6:8]
        if use_matrix:
            # Elementwise arithmetic in exactly the pure-Python order
            # (a00*x + a01*y + a02*z + tx, left to right): a BLAS matmul
            # may use FMA/vectorised sums, which can flip the sign of an
            # exact zero (-0.0 vs +0.0) and break bit-identical output.
            r00, r01, r02, tr0 = m12[0], m12[1], m12[2], m12[3]
            r10, r11, r12, tr1 = m12[4], m12[5], m12[6], m12[7]
            r20, r21, r22, tr2 = m12[8], m12[9], m12[10], m12[11]
            px = xp[:, :, 0]
            py = xp[:, :, 1]
            pz = xp[:, :, 2]
            p_xp = np.empty_like(xp)
            p_xp[:, :, 0] = px * r00 + py * r01 + pz * r02 + tr0
            p_xp[:, :, 1] = px * r10 + py * r11 + pz * r12 + tr1
            p_xp[:, :, 2] = px * r20 + py * r21 + pz * r22 + tr2
            nx = xn[:, :, 0]
            ny = xn[:, :, 1]
            nz = xn[:, :, 2]
            n_xp = np.empty_like(xn)
            n_xp[:, :, 0] = nx * r00 + ny * r01 + nz * r02
            n_xp[:, :, 1] = nx * r10 + ny * r11 + nz * r12
            n_xp[:, :, 2] = nx * r20 + ny * r21 + nz * r22
        else:
            p_xp = xp
            n_xp = xn
        # Blender axes: (x, y, z) -> (x, -z, y).
        pos = np.empty((ntri, 3, 3), dtype=np.float64)
        pos[:, :, 0] = p_xp[:, :, 0]
        pos[:, :, 1] = -p_xp[:, :, 2]
        pos[:, :, 2] = p_xp[:, :, 1]
        nrm = np.empty((ntri, 3, 3), dtype=np.float64)
        nrm[:, :, 0] = n_xp[:, :, 0]
        nrm[:, :, 1] = -n_xp[:, :, 2]
        nrm[:, :, 2] = n_xp[:, :, 1]
        # Degenerate: coincident corners, or a zero-area face (the face
        # normal length check subsumes the corner check, but keep both so
        # the mask matches the pure path exactly).
        p0 = pos[:, 0, :]
        p1 = pos[:, 1, :]
        p2 = pos[:, 2, :]
        same = ((p0 == p1).all(axis=1) | (p1 == p2).all(axis=1)
                | (p0 == p2).all(axis=1))
        e1 = p1 - p0
        e2 = p2 - p0
        fn = np.cross(e1, e2)
        fn_len = np.sqrt((fn * fn).sum(axis=1))
        keep = (~same) & (fn_len > 1e-20)
        skipped_degenerate = int(ntri - int(keep.sum()))
        if int(keep.sum()) == 0:
            return 0, skipped_degenerate, skipped_invalid
        pos = pos[keep]
        nrm = nrm[keep]
        uv = uv[keep]
        fn = fn[keep]
        fn_len = fn_len[keep]
        fn = fn / fn_len[:, None]
        # Vertex normals: normalise, or fall back to the face normal.
        ln = np.sqrt((nrm * nrm).sum(axis=2))
        good = ln > 1e-12
        ln_safe = np.where(good, ln, 1.0)
        nrm = np.where(good[:, :, None], nrm / ln_safe[:, :, None],
                       fn[:, None, :])
        n_out = int(keep.sum())
        positions.frombytes(np.ascontiguousarray(
            pos, dtype=np.float32).tobytes())
        normals.frombytes(np.ascontiguousarray(
            nrm, dtype=np.float32).tobytes())
        uvs.frombytes(np.ascontiguousarray(
            uv, dtype=np.float32).tobytes())
        face_materials.frombytes(np.full(
            n_out, mat_id, dtype=np.uint32).tobytes())
        result.manip_tri.frombytes(np.full(
            n_out, active_manip if active_manip is not None else -1,
            dtype=np.int32).tobytes())
        result.light_level_tri.frombytes(np.full(
            n_out,
            active_light_level if active_light_level is not None else -1,
            dtype=np.int32).tobytes())
        if animated_mode:
            result.anim_tri_nodes.frombytes(np.full(
                n_out, anim_tip, dtype=np.uint32).tobytes())
        # 0.12.0 (B1): one LOD index per emitted triangle.
        result.lod_tri.frombytes(np.full(
            n_out, lod_index, dtype=np.int32).tobytes())
        return n_out, skipped_degenerate, skipped_invalid

    def _current_material_id(draw_disabled: bool) -> int:
        """MaterialSpec for the current batch state (TRIS or LINES).

        0.12.0: factored out of emit_tris so a LINES command can get
        the same spec without emitting a triangle.  The key is every
        per-batch XP2B state, so batches that differ in any of these
        never share a MaterialSpec.
        """
        nonlocal material_specs
        blend_mode = current_blend_mode()
        key = (
            base_tex, lit_tex, normal_tex, gloss_tex,
            map_normal_tex, material_gloss_tex,
            round(state.diffuse[0], 4), round(state.diffuse[1], 4), round(state.diffuse[2], 4),
            round(state.emission[0], 4), round(state.emission[1], 4), round(state.emission[2], 4),
            round(state.shiny, 4), state.shiny_set, round(global_specular[0], 4),
            state.cull, blend_mode, round(state.alpha_cutoff, 4),
            state.cockpit_mode, state.cockpit_region, metalness,
            draw_disabled, state.solid_camera,
            # 0.11.0 (DESIGN-0.11 §0.1): per-batch material state that
            # XP2B reads from one material per mesh — batches that
            # differ in any of these must not share a MaterialSpec.
            state.hard_surface, state.hard_deck, state.poly_os,
            state.shadow_local, state.draped, state.shade,
            # 0.12.0 (DESIGN-0.12 §0.2/§5.1/§5.3/§5.5): HUD state,
            # cockpit luminance and the cockpit-device tuple are
            # per-material XP2B state too.
            state.hud_glass, state.cockpit_hud, state.cockpit_luminance,
            state.cockpit_device,
        )
        mat_id = material_map.get(key)
        if mat_id is None:
            mat_id = len(material_specs)
            material_map[key] = mat_id
            material_specs.append(MaterialSpec(
                index=mat_id,
                base_texture=base_tex,
                lit_texture=lit_tex,
                normal_texture=normal_tex,
                gloss_texture=gloss_tex,
                map_normal_texture=map_normal_tex,
                material_gloss_texture=material_gloss_tex,
                diffuse=state.diffuse,
                emission=state.emission,
                shiny=state.shiny,
                shiny_set=state.shiny_set,
                specular=global_specular[0],
                cull=state.cull,
                blend_mode=blend_mode,
                alpha_cutoff=state.alpha_cutoff,
                cockpit_mode=state.cockpit_mode,
                cockpit_region=state.cockpit_region,
                metalness=metalness,
                draw_disabled=draw_disabled,
                solid_camera=state.solid_camera,
                hard_surface=state.hard_surface,
                hard_deck=state.hard_deck,
                poly_os=state.poly_os,
                shadow_local=state.shadow_local,
                draped=state.draped,
                shade=state.shade,
                hud_glass=state.hud_glass,
                cockpit_hud=state.cockpit_hud,
                cockpit_luminance=state.cockpit_luminance,
                cockpit_device=state.cockpit_device,
            ))
        return mat_id

    def emit_tris(offset: int, count: int):
        nonlocal material_specs
        # 0.12.0 (B1): secondary LODs are imported now.  Only LODs
        # beyond XP2B's 4 buckets (MAX_LODS = 5) are skipped, with a
        # warning at the ATTR_LOD line.
        if lod_index >= 4:
            result.skipped_lod_triangles += count // 3
            return
        if count <= 0:
            return
        attach_pending_companions()
        if count % 3:
            result.warnings.append(
                f"TRIS count {count} is not a multiple of 3; trailing indices ignored"
            )
            count -= count % 3
        idx_len = len(indices)
        start = max(offset, 0)
        end = min(offset + count, idx_len)
        if start > offset or end < offset + count:
            result.warnings.append(
                f"TRIS {offset} {count} exceeds the index table ({idx_len} entries); clipped"
            )
        if (end - start) % 3:
            end -= (end - start) % 3
        ntri = (end - start) // 3
        if ntri <= 0:
            return
        result.triangle_count += ntri
        draw_disabled = not draw_enabled[0]
        if not include_hidden and draw_disabled and (active_manip is None or not preserve_clickspots):
            # 0.10.0: hidden triangles WITHOUT a manipulator are still
            # skipped, as in 0.9.0.  Hidden triangles WITH a manipulator
            # are click-spots: emit them (as no-draw geometry, see the
            # material key below) so the manipulator survives import and
            # re-export instead of being silently lost (DESIGN-0.10 §1).
            result.skipped_hidden_triangles += ntri
            return
        # 0.10.0: hidden-triangle counters count triangles actually
        # emitted (degenerate ones inside a hidden batch are dropped by
        # the emit paths below), so they are incremented at the end of
        # emit_tris, not here.

        mat_id = _current_material_id(draw_disabled)

        m = matrix_stack[-1]
        # In animation-rig mode geometry is stored raw (local); the transform
        # hierarchy is carried by anim_nodes instead.
        use_matrix = apply_animation_pose and not animated_mode and m != IDENTITY
        # Extract Blender-space rotation/translation once per TRIS batch.
        # p_b = C * (R_xp * p_xp + t_xp)
        a00, a01, a02, tx = m[0], m[1], m[2], m[3]
        a10, a11, a12, ty = m[4], m[5], m[6], m[7]
        a20, a21, a22, tz = m[8], m[9], m[10], m[11]

        # 0.8.1: numpy fast path for large batches (B738 cabin seats: 432k
        # tris in one file).  Any failure falls back to the pure-Python
        # loop below, which is the reference implementation; buffers are
        # truncated to their pre-call lengths first so a partial numpy
        # write can never duplicate triangles.
        if _np is not None and ntri >= _NUMPY_MIN_TRIS:
            _buf_lens = (len(positions), len(normals), len(uvs),
                         len(face_materials), len(result.manip_tri),
                         len(result.light_level_tri),
                         len(result.anim_tri_nodes), len(result.lod_tri))
            try:
                emitted, skipped_degenerate, skipped_invalid = (
                    _emit_tris_numpy(
                        start, end, mat_id, use_matrix,
                        (a00, a01, a02, tx, a10, a11, a12, ty,
                         a20, a21, a22, tz)))
            except Exception:
                del positions[_buf_lens[0]:]
                del normals[_buf_lens[1]:]
                del uvs[_buf_lens[2]:]
                del face_materials[_buf_lens[3]:]
                del result.manip_tri[_buf_lens[4]:]
                del result.light_level_tri[_buf_lens[5]:]
                del result.anim_tri_nodes[_buf_lens[6]:]
                del result.lod_tri[_buf_lens[7]:]
                _vt_np_cache[0] = None
                _vt_np_cache[1] = -1
            else:
                result.emitted_triangles += emitted
                result.skipped_degenerate_triangles += skipped_degenerate
                result.skipped_invalid_triangles += skipped_invalid
                if animated_mode:
                    result.anim_nodes[anim_tip].tri_count += emitted
                if draw_disabled:
                    result.emitted_hidden_triangles += emitted
                    if active_manip is not None:
                        result.hidden_manip_triangles += emitted
                return

        vt_count = len(vts)
        sqrt = math.sqrt

        local_add_pos = positions.append
        local_add_nrm = normals.append
        local_add_uv = uvs.append
        local_face_mats = face_materials.append

        skipped_degenerate = 0
        skipped_invalid = 0
        emitted = 0

        for i in range(start, end, 3):
            ia = indices[i]
            ib = indices[i + 1]
            ic = indices[i + 2]
            if ia < 0 or ib < 0 or ic < 0 or ia >= vt_count or ib >= vt_count or ic >= vt_count:
                skipped_invalid += 1
                continue
            a = vts[ia]
            b = vts[ib]
            c = vts[ic]

            # X-Plane stores front faces clockwise; Blender wants CCW.
            corners = (a, c, b)

            # Apply animation rest pose and convert to Blender coordinates.
            if use_matrix:
                p_list = []
                n_list = []
                for v in corners:
                    x, y, z = v[0], v[1], v[2]
                    mx = a00 * x + a01 * y + a02 * z + tx
                    my = a10 * x + a11 * y + a12 * z + ty
                    mz = a20 * x + a21 * y + a22 * z + tz
                    p_list.append((mx, -mz, my))
                    nx, ny, nz = v[3], v[4], v[5]
                    if nx == 0.0 and ny == 0.0 and nz == 0.0:
                        n_list.append((0.0, 0.0, 0.0))
                    else:
                        rnx = a00 * nx + a01 * ny + a02 * nz
                        rny = a10 * nx + a11 * ny + a12 * nz
                        rnz = a20 * nx + a21 * ny + a22 * nz
                        n_list.append((rnx, -rnz, rny))
                (p0, p1, p2) = p_list
                (n0, n1, n2) = n_list
            else:
                p0 = (a[0], -a[2], a[1])
                p1 = (c[0], -c[2], c[1])
                p2 = (b[0], -b[2], b[1])
                n0 = (a[3], -a[5], a[4])
                n1 = (c[3], -c[5], c[4])
                n2 = (b[3], -b[5], b[4])

            # Reject triangles whose corners collapse onto the same position
            # (Blender cannot build a valid polygon from them).
            if p0 == p1 or p1 == p2 or p0 == p2:
                skipped_degenerate += 1
                continue

            # Geometric face normal (for zero/missing vertex normals).  The
            # face is CCW after the winding swap above.
            e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
            fnx = e1y * e2z - e1z * e2y
            fny = e1z * e2x - e1x * e2z
            fnz = e1x * e2y - e1y * e2x
            fn_len = sqrt(fnx * fnx + fny * fny + fnz * fnz)
            if fn_len <= 1e-20:
                skipped_degenerate += 1
                continue
            fnx, fny, fnz = fnx / fn_len, fny / fn_len, fnz / fn_len

            local_add_pos(p0[0]); local_add_pos(p0[1]); local_add_pos(p0[2])
            local_add_pos(p1[0]); local_add_pos(p1[1]); local_add_pos(p1[2])
            local_add_pos(p2[0]); local_add_pos(p2[1]); local_add_pos(p2[2])

            for nx, ny, nz in (n0, n1, n2):
                ln = sqrt(nx * nx + ny * ny + nz * nz)
                if ln <= 1e-12:
                    local_add_nrm(fnx); local_add_nrm(fny); local_add_nrm(fnz)
                else:
                    inv = 1.0 / ln
                    local_add_nrm(nx * inv); local_add_nrm(ny * inv); local_add_nrm(nz * inv)

            local_add_uv(a[6]); local_add_uv(a[7])
            local_add_uv(c[6]); local_add_uv(c[7])
            local_add_uv(b[6]); local_add_uv(b[7])

            local_face_mats(mat_id)
            # Per-triangle attribute state (0.7.0): manipulator and light
            # level in effect for this batch, -1 = none.
            result.manip_tri.append(active_manip if active_manip is not None else -1)
            result.light_level_tri.append(active_light_level if active_light_level is not None else -1)
            # 0.12.0 (B1): one LOD index per emitted triangle.
            result.lod_tri.append(lod_index)
            if animated_mode:
                result.anim_tri_nodes.append(anim_tip)
            emitted += 1

        result.emitted_triangles += emitted
        result.skipped_degenerate_triangles += skipped_degenerate
        result.skipped_invalid_triangles += skipped_invalid
        if animated_mode:
            result.anim_nodes[anim_tip].tri_count += emitted
        if draw_disabled:
            result.emitted_hidden_triangles += emitted
            if active_manip is not None:
                result.hidden_manip_triangles += emitted

    handlers_ignore_counts = result.ignored_commands
    unknown_counts = result.unknown_commands

    def mark_ignored(keyword: str):
        handlers_ignore_counts[keyword] = handlers_ignore_counts.get(keyword, 0) + 1

    def note_cockpit_source(source: str):
        # 0.8.0: remember which file signal set is_cockpit (each once,
        # in file order) so auto-identification can tell a
        # GLOBAL_cockpit_lit-only file from one with hard cockpit content.
        if source not in result.cockpit_sources:
            result.cockpit_sources.append(source)

    # Local bindings for speed
    total_lines = len(lines)
    for line_no, raw_line in enumerate(lines[3:], start=4):
        if progress is not None and (line_no & 0xFFFF) == 0:
            # ~every 65,536 lines; cheap bit test, no modulo per line.
            progress(line_no, total_lines)
        line = raw_line.strip()
        if not line or line[0] == "#":
            continue
        # Fast dispatch for the two dominant record types.
        if line.startswith("VT"):
            parts = line.split()
            if len(parts) >= 9 and parts[0] == "VT":
                try:
                    vts.append((
                        float(parts[1]), float(parts[2]), float(parts[3]),
                        float(parts[4]), float(parts[5]), float(parts[6]),
                        float(parts[7]), float(parts[8]),
                    ))
                except ValueError:
                    result.warnings.append(f"Line {line_no}: malformed VT record ignored")
            elif parts and parts[0] == "VT":
                result.warnings.append(f"Line {line_no}: VT record needs 8 numbers")
            else:
                keyword = parts[0] if parts else line
                if _is_known_ignored(keyword):
                    mark_ignored(keyword)
                else:
                    unknown_counts[keyword] = unknown_counts.get(keyword, 0) + 1
            continue
        if line.startswith("IDX"):
            parts = line.split()
            keyword = parts[0]
            if keyword == "IDX":
                if len(parts) >= 2:
                    try:
                        indices.append(int(parts[1]))
                    except ValueError:
                        result.warnings.append(f"Line {line_no}: malformed IDX record ignored")
                continue
            if keyword == "IDX10":
                for token in parts[1:]:
                    try:
                        indices.append(int(token))
                    except ValueError:
                        result.warnings.append(f"Line {line_no}: malformed IDX10 value ignored")
                continue

        parts = line.split()
        keyword = parts[0]

        # Any command line other than a hide/show clears the "loop follows
        # a visibility rule" flag — except ANIM_keyframe_loop itself, which
        # needs to read the flag set by the preceding hide/show line
        # (VT/IDX data lines above do not touch it).
        if keyword != "ANIM_keyframe_loop":
            last_line_was_visibility = False

        if keyword == "TRIS":
            if len(parts) >= 3:
                emit_tris(_as_int(parts[1]), _as_int(parts[2]))
            else:
                result.warnings.append(f"Line {line_no}: malformed TRIS ignored")
        elif keyword == "TEXTURE":
            base_tex = normalize_texture_path(line[len("TEXTURE"):])
        elif keyword == "TEXTURE_LIT":
            lit_tex = normalize_texture_path(line[len("TEXTURE_LIT"):])
        elif keyword == "TEXTURE_NORMAL":
            normal_tex = normalize_texture_path(line[len("TEXTURE_NORMAL"):])
            result.has_texture_normal = True
        elif keyword == "TEXTURE_MAP":
            # 0.12.0 (DESIGN-0.12 §5.4): the three usages are
            # separate slots — 0.11.0 merged material_gloss + gloss
            # into one and lost one of them.
            rest = line[len("TEXTURE_MAP"):].strip()
            map_parts = rest.split(None, 1)
            if len(map_parts) == 2:
                usage, tex = map_parts[0].lower(), normalize_texture_path(map_parts[1])
                result.has_texture_map = True
                if usage == "normal":
                    map_normal_tex = tex
                elif usage == "material_gloss":
                    material_gloss_tex = tex
                elif usage == "gloss":
                    gloss_tex = tex
                else:
                    result.warnings.append(f"Line {line_no}: unknown TEXTURE_MAP usage '{usage}' ignored")
            else:
                result.warnings.append(f"Line {line_no}: malformed TEXTURE_MAP ignored")
        elif keyword == "GLOBAL_no_blend":
            blend_default_on = False
            if len(parts) >= 2:
                cutoff_default = max(0.0, min(1.0, _as_float(parts[1], 0.5)))
            state.blend_on = False
            state.alpha_cutoff = cutoff_default
        elif keyword == "GLOBAL_no_shadow":
            global_no_shadow = True
            state.shadow_local = False
        elif keyword == "GLOBAL_shadow_blend":
            # Blended when drawn, alpha-tested for shadows.
            if len(parts) >= 2:
                cutoff_default = max(0.0, min(1.0, _as_float(parts[1], 0.5)))
            blend_default_on = True
            state.blend_on = True
            state.shadow_blend = True
            state.alpha_cutoff = cutoff_default
        elif keyword == "BLEND_GLASS":
            glass_mode = True
            blend_default_on = True
            state.blend_on = True
        elif keyword == "NORMAL_METALNESS":
            metalness = True
        elif keyword == "GLOBAL_specular":
            if len(parts) >= 2:
                global_specular[0] = max(0.0, min(1.0, _as_float(parts[1])))
        elif keyword in ("GLOBAL_luminance", "GLOBAL_luminence"):
            # 0.12.0 (C3): baseline luminance for the LIT texture, in
            # nits, clamped at 65530 per the spec.  The second spelling
            # is the spec's own typo (L864); both mean the same value.
            if len(parts) >= 2:
                value = _as_int(parts[1], 0)
                if value > 65530:
                    result.warnings.append(
                        f"Line {line_no}: {keyword} {value} clamped "
                        "to 65530 (spec maximum)")
                    value = 65530
                result.global_luminance = max(0, value)
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed {keyword} ignored")
        elif keyword == "GLOBAL_tint":
            # 0.12.0 (D2): albedo / emissive tint ratios for instanced
            # scenery.  XP2B only writes it under an instanced-scenery
            # export type, which this importer never sets — the
            # Blender side warns about that.
            if len(parts) >= 3:
                result.global_tint = (
                    max(0.0, min(1.0, _as_float(parts[1]))),
                    max(0.0, min(1.0, _as_float(parts[2]))),
                )
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed GLOBAL_tint ignored")
        elif keyword == "ATTR_LOD":
            if len(parts) >= 3:
                near, far = _as_float(parts[1]), _as_float(parts[2])
                # 0.12.0 (B1): XP2B caps at 4 buckets (MAX_LODS = 5).
                # A 5th+ LOD warns and is skipped (its triangles count
                # as skipped_lod_triangles in emit_tris).
                if len(result.lods) >= 4:
                    result.lods_skipped += 1
                    result.warnings.append(
                        f"Line {line_no}: ATTR_LOD {near:g} {far:g} is "
                        "LOD 5 or later; XPlane2Blender supports at most "
                        "4 LODs, so this LOD is skipped")
                    if not in_lod:
                        in_lod = True
                    else:
                        lod_index += 1
                    reset_for_lod()
                    continue
                if near != int(near) or far != int(far):
                    result.warnings.append(
                        f"Line {line_no}: ATTR_LOD {near:g} {far:g} has "
                        "non-integer ranges; rounded to integers "
                        "(XPlane2Blender stores LOD ranges as ints)")
                    near, far = round(near), round(far)
                result.lods.append(LODInfo(near, far))
                if not in_lod:
                    in_lod = True
                else:
                    lod_index += 1
                reset_for_lod()
            else:
                result.warnings.append(f"Line {line_no}: malformed ATTR_LOD ignored")
        elif keyword == "ATTR_LOD_draped":
            # 0.12.0 (B1): max LOD distance for draped geometry;
            # 0 = absent (draped takes the max OBJ LOD distance).
            if len(parts) >= 2:
                result.lod_draped = _as_float(parts[1])
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed ATTR_LOD_draped ignored")
        elif keyword == "ANIM_begin":
            matrix_stack.append(matrix_stack[-1])
            if animated_mode:
                anim_scope_stack.append(anim_tip)
                scope_vis.append(None)
        elif keyword == "ANIM_end":
            if len(matrix_stack) > 1:
                matrix_stack.pop()
            if animated_mode and anim_scope_stack:
                anim_tip = anim_scope_stack.pop()
                if scope_vis:
                    scope_vis.pop()
        elif keyword in ("ANIM_hide", "ANIM_show"):
            # ANIM_hide v1 v2 [dataref] / ANIM_show v1 v2 [dataref].  The
            # dataref may be absent (Laminar writes "ANIM_hide 0 0
            # #hide_ever" with only a comment).  In rig mode the rule is
            # attached to a visibility node in the current scope; in static
            # mode it is only counted (see DESIGN-0.7.md §2).
            result.visibility_lines += 1
            v1 = _as_float(parts[1]) if len(parts) > 1 else 0.0
            v2 = _as_float(parts[2]) if len(parts) > 2 else 0.0
            # The dataref may be absent: Laminar writes "ANIM_hide 0 0
            # #hide_ever" with only a comment token in its place.
            dataref = ""
            if len(parts) > 3 and not parts[3].startswith("#"):
                dataref = parts[3]
            if animated_mode:
                vis_idx: Optional[int] = None
                if scope_vis:
                    vis_idx = scope_vis[-1]
                elif top_vis is not None:
                    vis_idx = top_vis
                if vis_idx is None:
                    add_anim_node("visibility")
                    vis_idx = len(result.anim_nodes) - 1
                    if scope_vis:
                        scope_vis[-1] = vis_idx
                    else:
                        top_vis = vis_idx
                rule = VisibilityRule(
                    kind="hide" if keyword == "ANIM_hide" else "show",
                    v1=v1, v2=v2, dataref=dataref,
                )
                result.anim_nodes[vis_idx].visibility.append(rule)
                last_vis_record = (vis_idx, len(result.anim_nodes[vis_idx].visibility) - 1)
                last_line_was_visibility = True
        elif keyword == "ANIM_keyframe_loop":
            # The key table repeats (wraps) instead of clamping.  Attribution
            # (DESIGN-0.7.md §3): pending block > preceding visibility rule
            # > most recent keyed node in scope.
            result.loop_lines += 1
            loop_value = _as_float(parts[1]) if len(parts) > 1 else 0.0
            if pending_rot is not None:
                pending_rot_loop = loop_value
            elif pending_trans is not None:
                pending_trans_loop = loop_value
            elif last_line_was_visibility and last_vis_record is not None:
                node_idx, rule_idx = last_vis_record
                result.anim_nodes[node_idx].visibility[rule_idx].loop = loop_value
            elif last_keyed_node is not None:
                result.anim_nodes[last_keyed_node].loop = loop_value
            else:
                result.loop_lines_unattached += 1
                result.warnings.append(
                    f"Line {line_no}: ANIM_keyframe_loop {loop_value} has no "
                    "keyed block or visibility rule to attach to"
                )
        elif keyword == "ANIM_trans":
            # Canonical form: ANIM_trans x1 y1 z1 x2 y2 z2 v1 v2 [dataref]
            # Older XPlane2Blender builds omit the dataref and, when there is
            # no range, also x2 y2 z2 / v1 v2:
            #   ANIM_trans x1 y1 z1 x2 y2 z2            (7 tokens)
            #   ANIM_trans x1 y1 z1                     (4 tokens)
            if (apply_animation_pose or animated_mode) and len(parts) >= 4:
                vals = [_as_float(tok) for tok in parts[1:]]
                range_dataref = ""
                rated_keys = []
                if len(vals) >= 8:
                    x1, y1, z1, x2, y2, z2, v1, v2 = vals[:8]
                    range_dataref = parts[9] if len(parts) >= 10 else ""
                    at = 0.0 if animation_value is None else animation_value
                    ground_rest = False
                    if range_dataref and any(
                        abs(a - b) > 1e-12
                        for a, b in ((x1, x2), (y1, y2), (z1, z2))
                    ):
                        rated_keys = sorted(
                            ((v1, (x1, y1, z1)), (v2, (x2, y2, z2))),
                            key=lambda item: item[0],
                        )
                        if animation_value is None and _keys_are_animated(rated_keys):
                            at, ground_rest = _rest_value(
                                range_dataref, rated_keys)
                    static_mat = mat_translation(
                        _range_value_at(x1, x2, v1, v2, at),
                        _range_value_at(y1, y2, v1, v2, at),
                        _range_value_at(z1, z2, v1, v2, at),
                    )
                else:
                    # No dataref range: static placement.  When both triples are
                    # written they are identical in files from this exporter;
                    # without a dataref there is nothing to interpolate.
                    static_mat = mat_translation(vals[0], vals[1], vals[2])
                post_multiply(static_mat)
                if animated_mode:
                    keys = list(rated_keys)
                    if keys and _keys_are_animated(keys):
                        result.keyframe_blocks += 1
                        result.evaluated_keyframe_blocks += 1
                        rest_value, ground_rest = _rest_value(range_dataref, keys)
                        if ground_rest:
                            result.ground_keyframe_blocks += 1
                        rest_vals = _keys_value_at(keys, rest_value)
                        add_anim_node(
                            "keyed_trans",
                            dataref=range_dataref,
                            keys=keys,
                            rest_dataref_value=rest_value,
                            rest_translation=tuple(rest_vals[:3]),
                        )
                        last_keyed_node = len(result.anim_nodes) - 1
                    else:
                        add_static_anim_node(static_mat, dataref=range_dataref, keys=keys)
        elif keyword == "ANIM_rotate":
            # Canonical form: ANIM_rotate x y z r1 r2 v1 v2 [dataref]
            # Older XPlane2Blender builds write static rotations as:
            #   ANIM_rotate x y z r1 r2                 (6 tokens)
            #   ANIM_rotate x y z r1                    (5 tokens)
            if (apply_animation_pose or animated_mode) and len(parts) >= 5:
                vals = [_as_float(tok) for tok in parts[1:]]
                axis = (vals[0], vals[1], vals[2])
                range_dataref = ""
                rated_keys = []
                if len(vals) >= 7:
                    r1, r2, v1, v2 = vals[3], vals[4], vals[5], vals[6]
                    range_dataref = parts[8] if len(parts) >= 9 else ""
                    at = 0.0 if animation_value is None else animation_value
                    if range_dataref and abs(r1 - r2) > 1e-12:
                        rated_keys = sorted(((v1, (r1,)), (v2, (r2,))),
                                            key=lambda item: item[0])
                        if animation_value is None and _keys_are_animated(rated_keys):
                            at, ground_rest = _rest_value(
                                range_dataref, rated_keys)
                    angle = _range_value_at(r1, r2, v1, v2, at)
                else:
                    angle = vals[3]
                static_mat = mat_rotation(axis, angle)
                post_multiply(static_mat)
                if animated_mode:
                    keys = list(rated_keys)
                    if keys and _keys_are_animated(keys):
                        result.keyframe_blocks += 1
                        result.evaluated_keyframe_blocks += 1
                        rest_value, ground_rest = _rest_value(range_dataref, keys)
                        if ground_rest:
                            result.ground_keyframe_blocks += 1
                        rest_scalar = _keys_value_at(keys, rest_value)[0]
                        add_anim_node(
                            "keyed_rot",
                            axis=axis,
                            dataref=range_dataref,
                            keys=keys,
                            rest_dataref_value=rest_value,
                            rest_scalar=rest_scalar,
                        )
                        last_keyed_node = len(result.anim_nodes) - 1
                    else:
                        add_static_anim_node(static_mat, dataref=range_dataref, keys=keys)
        elif keyword == "ANIM_rotate_begin":
            result.keyframe_blocks += 1
            pending_rot_loop = 0.0
            pending_rot = ((_as_float(parts[1]) if len(parts) > 1 else 0.0,
                            _as_float(parts[2]) if len(parts) > 2 else 0.0,
                            _as_float(parts[3]) if len(parts) > 3 else 0.0),
                           parts[4] if len(parts) > 4 else "", [],
                           matrix_stack[-1])
        elif keyword == "ANIM_rotate_key":
            if pending_rot is not None and len(parts) >= 3:
                pending_rot[2].append((_as_float(parts[1]), (_as_float(parts[2]),)))
        elif keyword == "ANIM_rotate_end":
            if pending_rot is not None:
                axis, dataref, keys, base = pending_rot
                angle = None
                ground_rest = False
                created_node = None
                if keys and (apply_animation_pose or animated_mode):
                    animated_block = _keys_are_animated(keys)
                    if animation_value is not None:
                        values = _keys_value_at(keys, animation_value)
                        if values:
                            angle = values[0]
                    else:
                        rest_value, ground_rest = _rest_value(dataref, keys)
                        angle = _keys_value_at(keys, rest_value)[0]
                    if angle is not None and animated_mode:
                        nodes_before = len(result.anim_nodes)
                        if animated_block:
                            rest_value, _ = _rest_value(dataref, keys)
                            add_anim_node(
                                "keyed_rot",
                                axis=axis,
                                dataref=dataref,
                                keys=sorted(keys, key=lambda item: item[0]),
                                rest_dataref_value=rest_value,
                                rest_scalar=_keys_value_at(keys, rest_value)[0],
                                loop=pending_rot_loop,
                            )
                            last_keyed_node = len(result.anim_nodes) - 1
                        else:
                            # A loop on a constant block has no dataref entry
                            # to carry it: count it and say so.
                            if pending_rot_loop:
                                result.warnings.append(
                                    f"Line {line_no}: ANIM_keyframe_loop "
                                    f"{pending_rot_loop} on a constant rotate "
                                    "block has no effect"
                                )
                            add_static_anim_node(
                                mat_rotation(axis, angle),
                                dataref=dataref,
                                keys=sorted(keys, key=lambda item: item[0]),
                            )
                        if len(result.anim_nodes) > nodes_before:
                            created_node = len(result.anim_nodes) - 1
                if angle is not None:
                    rot = mat_rotation(axis, angle)
                    matrix_stack[-1] = mat_insert_after(
                        base, rot, matrix_stack[-1])
                    result.evaluated_keyframe_blocks += 1
                    if ground_rest:
                        result.ground_keyframe_blocks += 1
                resolve_lights_pending(created_node)
            pending_rot = None
            pending_rot_loop = 0.0
        elif keyword == "ANIM_trans_begin":
            result.keyframe_blocks += 1
            pending_trans_loop = 0.0
            pending_trans = (parts[1] if len(parts) > 1 else "", [], matrix_stack[-1])
        elif keyword == "ANIM_trans_key":
            if pending_trans is not None and len(parts) >= 5:
                pending_trans[1].append((_as_float(parts[1]), (
                    _as_float(parts[2]), _as_float(parts[3]), _as_float(parts[4]),
                )))
        elif keyword == "ANIM_trans_end":
            if pending_trans is not None:
                dataref, keys, base = pending_trans
                values = None
                ground_rest = False
                created_node = None
                if keys and (apply_animation_pose or animated_mode):
                    animated_block = _keys_are_animated(keys)
                    if animation_value is not None:
                        values = _keys_value_at(keys, animation_value)
                    else:
                        rest_value, ground_rest = _rest_value(dataref, keys)
                        values = _keys_value_at(keys, rest_value)
                    if values and animated_mode:
                        nodes_before = len(result.anim_nodes)
                        if animated_block:
                            rest_value, _ = _rest_value(dataref, keys)
                            rest_values = _keys_value_at(keys, rest_value)
                            add_anim_node(
                                "keyed_trans",
                                dataref=dataref,
                                keys=sorted(keys, key=lambda item: item[0]),
                                rest_dataref_value=rest_value,
                                rest_translation=(rest_values[0], rest_values[1], rest_values[2]),
                                loop=pending_trans_loop,
                            )
                            last_keyed_node = len(result.anim_nodes) - 1
                        else:
                            if pending_trans_loop:
                                result.warnings.append(
                                    f"Line {line_no}: ANIM_keyframe_loop "
                                    f"{pending_trans_loop} on a constant "
                                    "translate block has no effect"
                                )
                            add_static_anim_node(
                                mat_translation(values[0], values[1], values[2]),
                                dataref=dataref,
                                keys=sorted(keys, key=lambda item: item[0]),
                            )
                        if len(result.anim_nodes) > nodes_before:
                            created_node = len(result.anim_nodes) - 1
                if values:
                    trans = mat_translation(values[0], values[1], values[2])
                    matrix_stack[-1] = mat_insert_after(
                        base, trans, matrix_stack[-1])
                    result.evaluated_keyframe_blocks += 1
                    if ground_rest:
                        result.ground_keyframe_blocks += 1
                resolve_lights_pending(created_node)
            pending_trans = None
            pending_trans_loop = 0.0
        elif keyword == "ATTR_reset":
            state.reset_material()
        elif keyword in ("ATTR_diffuse_rgb", "ATTR_diffuse"):
            if len(parts) >= 4:
                state.diffuse = (
                    max(0.0, _as_float(parts[1], 1.0)),
                    max(0.0, _as_float(parts[2], 1.0)),
                    max(0.0, _as_float(parts[3], 1.0)),
                )
        elif keyword == "ATTR_emission_rgb":
            if len(parts) >= 4:
                state.emission = (
                    max(0.0, _as_float(parts[1])),
                    max(0.0, _as_float(parts[2])),
                    max(0.0, _as_float(parts[3])),
                )
        elif keyword == "ATTR_shiny_rat":
            if len(parts) >= 2:
                state.shiny = max(0.0, _as_float(parts[1]))
                state.shiny_set = True
        elif keyword == "ATTR_no_cull":
            state.cull = False
        elif keyword == "ATTR_cull":
            state.cull = True
        elif keyword == "ATTR_no_blend":
            state.blend_on = False
            state.shadow_blend = False
            if len(parts) >= 2:
                state.alpha_cutoff = max(0.0, min(1.0, _as_float(parts[1], 0.5)))
        elif keyword == "ATTR_blend":
            state.blend_on = True
            state.shadow_blend = False
        elif keyword == "ATTR_shadow_blend":
            state.blend_on = True
            state.shadow_blend = True
            if len(parts) >= 2:
                state.alpha_cutoff = max(0.0, min(1.0, _as_float(parts[1], 0.5)))
        elif keyword == "ATTR_hud_glass":
            # 0.12.0 (C1): per-batch HUD-glass state (object prop in
            # XP2B, so it joins the bucket key on the Blender side).
            state.hud_glass = True
        elif keyword == "ATTR_hud_reset":
            state.hud_glass = False
        elif keyword == "ATTR_cockpit_hud":
            # 0.14.1 (FIX-B): legacy HUD-quad attribute (the F-14's
            # F-14D_hud_image.obj).  Not in the current OBJ8 spec and
            # unknown to stock XPlane2Blender, which declares it but
            # never writes it — carried on the material instead (see
            # MaterialSpec.cockpit_hud) and restored by the P13 patch
            # hook at export time.  There is no *_reset form for it.
            state.cockpit_hud = True
        elif keyword == "ATTR_cockpit":
            state.cockpit_mode = "cockpit"
            result.is_cockpit = True
            note_cockpit_source("ATTR_cockpit")
            # 0.12.0 (C3): trailing cockpit luminance (XP12).
            if len(parts) >= 2:
                try:
                    state.cockpit_luminance = int(float(parts[1]))
                except ValueError:
                    result.warnings.append(
                        f"Line {line_no}: malformed ATTR_cockpit "
                        f"luminance '{parts[1]}' ignored")
        elif keyword == "ATTR_cockpit_region":
            state.cockpit_mode = "region"
            result.is_cockpit = True
            note_cockpit_source("ATTR_cockpit_region")
            # OBJ8 usually writes this bare (region 0 / no number); when a
            # region number is given, keep it so re-export preserves it.
            if len(parts) >= 2:
                try:
                    state.cockpit_region = int(float(parts[1]))
                except (TypeError, ValueError):
                    state.cockpit_region = None
            else:
                state.cockpit_region = None
            # 0.12.0 (C3): trailing cockpit luminance (XP12).
            if len(parts) >= 3:
                try:
                    state.cockpit_luminance = int(float(parts[2]))
                except ValueError:
                    result.warnings.append(
                        f"Line {line_no}: malformed ATTR_cockpit_region "
                        f"luminance '{parts[2]}' ignored")
        elif keyword == "ATTR_cockpit_lit_only":
            state.cockpit_mode = "lit_only"
            result.is_cockpit = True
            note_cockpit_source("ATTR_cockpit_lit_only")
            # 0.12.0 (C3): trailing cockpit luminance (XP12).
            if len(parts) >= 2:
                try:
                    state.cockpit_luminance = int(float(parts[1]))
                except ValueError:
                    result.warnings.append(
                        f"Line {line_no}: malformed ATTR_cockpit_lit_only "
                        f"luminance '{parts[1]}' ignored")
        elif keyword == "ATTR_no_cockpit":
            state.cockpit_mode = None
            state.cockpit_region = None
            state.cockpit_luminance = None
            state.cockpit_device = None
        elif keyword == "ATTR_cockpit_device":
            # Keeps the object's albedo; only the emissive image is dynamic.
            # 0.8.0: recorded as a Tier-1 cockpit signal for
            # auto-identification (DETECTION-DESIGN.md E9).  It does NOT set
            # a cockpit material mode: unlike ATTR_cockpit it is not a
            # dynamic panel texture.
            # 0.12.0 (C5): 0.11.0 only COUNTED these lines — the device
            # name, bus bitfield, lighting channel, auto_adjust (and
            # trailing luminance, C3) are stored now, so the re-export
            # writes the device line back (XP2B: mat.xplane
            # cockpit_feature = "device").
            result.is_cockpit = True
            result.cockpit_device_lines += 1
            note_cockpit_source("ATTR_cockpit_device")
            if len(parts) >= 5:
                try:
                    bus = int(parts[2])
                    channel = int(parts[3])
                    auto_adjust = parts[4].lower() in ("1", "true")
                    luminance = None
                    if len(parts) >= 6:
                        luminance = int(float(parts[5]))
                    state.cockpit_device = (
                        parts[1], bus, channel, auto_adjust, luminance)
                    if luminance is not None:
                        state.cockpit_luminance = luminance
                except ValueError:
                    result.warnings.append(
                        f"Line {line_no}: malformed ATTR_cockpit_device "
                        "ignored (device parameters kept from the "
                        "previous state)")
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed ATTR_cockpit_device "
                    "ignored (needs name, bus, channel, auto_adjust)")
        elif keyword == "GLOBAL_cockpit_lit":
            result.is_cockpit = True
            note_cockpit_source("GLOBAL_cockpit_lit")
        elif keyword.startswith("ATTR_manip_"):
            # Manipulators are attribute state: the active manipulator
            # applies to following TRIS batches until replaced (independent
            # of ANIM_begin/ANIM_end nesting).  See DESIGN-0.7.md §4.
            result.manipulator_lines += 1
            subtype = keyword[len("ATTR_manip_"):]
            if subtype == "none":
                # Explicitly no manipulator on following batches.
                active_manip = None
            elif subtype == "wheel":
                delta = _as_float(parts[1]) if len(parts) > 1 else 0.0
                pending_wheel_delta = delta
                pending_raw_lines.append(line)
            elif subtype == "keyframe":
                if len(parts) >= 3:
                    row = (_as_float(parts[1]), _as_float(parts[2]))
                    pending_keyframes.append(row)
                    pending_raw_lines.append(line)
            else:
                params = tuple(_manip_token(tok) for tok in _strip_comment_tokens(parts[1:]))
                manip = Manipulator(
                    type=subtype,
                    lod=lod_index,
                    params=params,
                    detented=pending_detent_axis is not None or pending_detented,
                    detent_axis=pending_detent_axis,
                    detent_ranges=list(pending_detent_ranges),
                    keyframes=list(pending_keyframes),
                    wheel_delta=pending_wheel_delta,
                    verbatim=subtype == "device" or subtype not in _MANIP_TYPES,
                    raw_lines=list(pending_raw_lines) + [line],
                )
                pending_detent_axis = None
                pending_detented = False
                pending_detent_ranges = []
                pending_keyframes = []
                pending_wheel_delta = None
                pending_raw_lines = []
                result.manipulators.append(manip)
                active_manip = len(result.manipulators) - 1
                result.is_cockpit = True
                note_cockpit_source("manipulator")
        elif keyword == "ATTR_axis_detented":
            # ATTR_axis_detented dx dy dz v1 v2 dataref — the detent axis
            # for a drag_axis / drag_rotate manipulator.  Companion state:
            # consumed by the next ATTR_manip_* line, or attached to the
            # active manipulator at the next TRIS (see
            # attach_pending_companions).
            if len(parts) >= 7:
                pending_detent_axis = (
                    _as_float(parts[1]), _as_float(parts[2]), _as_float(parts[3]),
                    _as_float(parts[4]), _as_float(parts[5]), parts[6],
                )
                pending_raw_lines.append(line)
            else:
                # Bare ATTR_axis_detented: detented, no axis vector.
                pending_detented = True
                pending_raw_lines.append(line)
        elif keyword == "ATTR_axis_detent_range":
            if len(parts) >= 4:
                row = (_as_float(parts[1]), _as_float(parts[2]), _as_float(parts[3]))
                pending_detent_ranges.append(row)
                pending_raw_lines.append(line)
        elif keyword == "ATTR_light_level":
            if len(parts) >= 4:
                level = LightLevel(
                    v1=_as_float(parts[1]),
                    v2=_as_float(parts[2]),
                    dataref=parts[3],
                    brightness=_as_float(parts[4]) if len(parts) > 4 else None,
                )
                result.light_levels.append(level)
                active_light_level = len(result.light_levels) - 1
            else:
                result.warnings.append(f"Line {line_no}: malformed ATTR_light_level ignored")
        elif keyword == "ATTR_light_level_reset":
            active_light_level = None
        elif keyword in ("LIGHT_PARAM", "LIGHT_NAMED", "LIGHT_CUSTOM", "LIGHT_SPILL_CUSTOM"):
            result.light_lines += 1
            # 0.12.0 (B1): lights import from every LOD (tagged with
            # it); LOD 5+ has no XP2B bucket, so its lights are skipped
            # with the LOD (the ATTR_LOD line already warned).
            if lod_index < 4:
                pending_block = pending_rot is not None or pending_trans is not None
                record: Optional[LightRecord] = None
                if keyword == "LIGHT_PARAM":
                    if len(parts) >= 5:
                        # 0.14.1 (Fix A): keep the XP12 photometric "cd"
                        # suffix verbatim in the params (e.g. 765000cd)
                        # — 0.14.0 (B1) stripped it here and the
                        # re-export lost the unit.  Only the flag is
                        # recorded; the P13 patch hook strips the suffix
                        # for XP2B's float() validation at export time.
                        tokens = _strip_comment_tokens(parts[5:])
                        photometric = any(
                            _PHOTOMETRIC_CD_RE.match(tok) is not None
                            for tok in tokens)
                        if photometric:
                            cd_preserved += 1
                        params = " ".join(tokens)
                        if not params:
                            # XPlane2Blender cancels the whole export over an
                            # empty parameter box: record, warn, do not import.
                            result.lights_skipped_empty_params += 1
                            result.warnings.append(
                                f"Line {line_no}: LIGHT_PARAM '{parts[1]}' has no "
                                "parameters; it is not imported"
                            )
                        else:
                            pos = (_as_float(parts[2]), _as_float(parts[3]), _as_float(parts[4]))
                            record = LightRecord(
                                kind="param", name=parts[1], position=pos,
                                world_position_blender=_light_world_blender(*pos),
                                params=params, node=anim_tip, lod=lod_index,
                                pending=pending_block, line_no=line_no,
                                photometric_cd=photometric,
                            )
                    else:
                        result.warnings.append(f"Line {line_no}: malformed LIGHT_PARAM ignored")
                elif keyword == "LIGHT_NAMED":
                    if len(parts) >= 5:
                        pos = (_as_float(parts[2]), _as_float(parts[3]), _as_float(parts[4]))
                        record = LightRecord(
                            kind="named", name=parts[1], position=pos,
                            world_position_blender=_light_world_blender(*pos),
                            node=anim_tip, lod=lod_index,
                            pending=pending_block, line_no=line_no,
                        )
                    else:
                        result.warnings.append(f"Line {line_no}: malformed LIGHT_NAMED ignored")
                else:
                    # LIGHT_CUSTOM / LIGHT_SPILL_CUSTOM: position first, then
                    # the verbatim parameter text.
                    if len(parts) >= 4:
                        pos = (_as_float(parts[1]), _as_float(parts[2]), _as_float(parts[3]))
                        record = LightRecord(
                            kind="custom" if keyword == "LIGHT_CUSTOM" else "spill_custom",
                            position=pos,
                            world_position_blender=_light_world_blender(*pos),
                            params=" ".join(_strip_comment_tokens(parts[4:])),
                            node=anim_tip, lod=lod_index,
                            pending=pending_block, line_no=line_no,
                        )
                    else:
                        result.warnings.append(f"Line {line_no}: malformed {keyword} ignored")
                if record is not None:
                    result.lights.append(record)
                    if record.pending:
                        lights_pending.append(len(result.lights) - 1)
        elif keyword == "LIGHTS":
            if len(parts) >= 3:
                result.lights_table = (_as_int(parts[1]), _as_int(parts[2]))
        elif keyword == "VLIGHT":
            # Old-style light table row: position + colour.  Stored as a
            # light record (kind "vlight") so the Blender side can import it.
            result.light_lines += 1
            if lod_index < 4 and len(parts) >= 7:
                pos = (_as_float(parts[1]), _as_float(parts[2]), _as_float(parts[3]))
                color = (_as_float(parts[4]), _as_float(parts[5]), _as_float(parts[6]))
                record = LightRecord(
                    kind="vlight", position=pos,
                    world_position_blender=_light_world_blender(*pos),
                    color=color, node=anim_tip, lod=lod_index,
                    pending=pending_rot is not None or pending_trans is not None,
                )
                result.lights.append(record)
                if record.pending:
                    lights_pending.append(len(result.lights) - 1)
        elif keyword == "ATTR_draw_disable":
            draw_enabled[0] = False
        elif keyword == "ATTR_draw_enable":
            draw_enabled[0] = True
        elif keyword == "ATTR_solid_camera":
            # 0.10.0: camera-collision state, per-batch like
            # draw_enabled — tracked into MaterialSpec.solid_camera.
            state.solid_camera = True
        elif keyword == "ATTR_no_solid_camera":
            state.solid_camera = False
        elif keyword in ("ATTR_hard", "ATTR_hard_deck"):
            # 0.11.0 (DESIGN-0.11 A2): hard surface state, per-batch.
            # Bare ATTR_hard (no surface name) means a smooth surface
            # per the spec; XP2B has no bare form, so it maps to
            # surfaceType "smooth" (re-export writes "ATTR_hard smooth"
            # — sim-equivalent) with a warning.  Unknown names warn
            # and drop to no-hard; nothing is invented.
            deck = keyword == "ATTR_hard_deck"
            if len(parts) >= 2:
                surface = parts[1].lower()
                if surface not in _HARD_SURFACES:
                    result.warnings.append(
                        f"Line {line_no}: unknown hard surface "
                        f"'{parts[1]}' ignored (kept no-hard)")
                    state.hard_surface = None
                    state.hard_deck = False
                else:
                    state.hard_surface = surface
                    state.hard_deck = deck
            elif deck and state.hard_surface is not None:
                # 0.11.0 correction to DESIGN-0.11 A2 (which maps a bare
                # ATTR_hard_deck to smooth): in the OBJ8 spec
                # ATTR_hard_deck is a flag, not a surface setter — a bare
                # deck after "ATTR_hard asphalt" means an asphalt deck,
                # not a smooth one.  Keep the current surface; only a
                # bare deck with no surface set yet defaults to smooth.
                state.hard_deck = True
            else:
                result.warnings.append(
                    f"Line {line_no}: bare {keyword} means a smooth "
                    "surface; re-export writes 'ATTR_hard smooth'")
                state.hard_surface = "smooth"
                state.hard_deck = deck
        elif keyword == "ATTR_no_hard":
            state.hard_surface = None
            state.hard_deck = False
        elif keyword == "ATTR_poly_os":
            # 0.11.0 (DESIGN-0.11 A3): polygon offset, per-batch.
            # Non-integer or negative values warn and keep the previous
            # state (the spec only allows non-negative integers).
            if len(parts) >= 2:
                try:
                    value = int(parts[1])
                    if value < 0:
                        raise ValueError
                    state.poly_os = value
                except ValueError:
                    result.warnings.append(
                        f"Line {line_no}: malformed ATTR_poly_os "
                        f"'{parts[1]}' ignored")
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed ATTR_poly_os ignored")
        elif keyword == "ATTR_shadow":
            # 0.11.0 (DESIGN-0.11 A4).
            state.shadow_local = True
        elif keyword == "ATTR_no_shadow":
            state.shadow_local = False
        elif keyword == "ATTR_draped":
            # 0.11.0 (DESIGN-0.11 A5).
            state.draped = True
        elif keyword == "ATTR_no_draped":
            state.draped = False
        elif keyword == "ATTR_shade_flat":
            # 0.11.0 (DESIGN-0.11 A11): per-batch shading.  The literal
            # lines never come back (XP2B has no shade writer); the
            # effect is preserved via polygon.use_smooth + normals.
            state.shade = "flat"
        elif keyword == "ATTR_shade_smooth":
            state.shade = "smooth"
        elif keyword in ("ATTR_layer_group", "ATTR_layer_group_draped"):
            # 0.11.0 (DESIGN-0.11 A6): header state, not per-batch.
            # Unknown groups warn and are ignored; offsets clamp to
            # -5..5 (the XP2B property range) with a warning.
            group = parts[1].lower() if len(parts) >= 2 else "none"
            offset = _as_int(parts[2], 0) if len(parts) >= 3 else 0
            if group not in _LAYER_GROUPS:
                result.warnings.append(
                    f"Line {line_no}: unknown layer group '{group}' "
                    "ignored")
            else:
                if offset < -5 or offset > 5:
                    result.warnings.append(
                        f"Line {line_no}: layer group offset {offset} "
                        "clamped to -5..5")
                    offset = max(-5, min(5, offset))
                if keyword == "ATTR_layer_group":
                    result.layer_group = (group, offset)
                else:
                    result.layer_group_draped = (group, offset)
        elif keyword == "TILTED":
            # 0.11.0 (DESIGN-0.11 A7): scenery-only header flag.
            result.tilted = True
        elif keyword == "COCKPIT_REGION":
            # 0.11.0 (DESIGN-0.11 A8): up to 4 rectangles, in file
            # order, as raw (left, bottom, right, top).  Extra regions
            # warn and are dropped; left/bottom clamp to 0..2048.
            if len(parts) >= 5:
                if len(result.cockpit_regions) >= 4:
                    result.warnings.append(
                        f"Line {line_no}: more than 4 COCKPIT_REGION "
                        "lines; extras ignored")
                else:
                    left = max(0, min(2048, _as_int(parts[1])))
                    bottom = max(0, min(2048, _as_int(parts[2])))
                    right = _as_int(parts[3])
                    top = _as_int(parts[4])
                    if (left != _as_int(parts[1])
                            or bottom != _as_int(parts[2])):
                        result.warnings.append(
                            f"Line {line_no}: COCKPIT_REGION left/bottom "
                            "clamped to 0..2048")
                    result.cockpit_regions.append(
                        (left, bottom, right, top))
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed COCKPIT_REGION ignored")
        elif keyword == "VLINE":
            # 0.12.0 (B2): 0.11.0 dropped these rows (a bare ``pass``)
            # — the line vertex table is stored now, in Blender space
            # like the VT table (position + RGB 0-1).  The table is
            # file-global: rows are kept whatever LOD is current.
            if len(parts) >= 7:
                try:
                    x, y, z = (_as_float(parts[1]), _as_float(parts[2]),
                               _as_float(parts[3]))
                    r, g, b = (_as_float(parts[4]), _as_float(parts[5]),
                               _as_float(parts[6]))
                except ValueError:
                    result.warnings.append(
                        f"Line {line_no}: malformed VLINE ignored")
                else:
                    bx, by, bz = _vline_blender(x, y, z)
                    result.line_vertices.append((bx, by, bz, r, g, b))
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed VLINE ignored")
        elif keyword == "LINES":
            # 0.12.0 (B2): one record per LINES line, into the SHARED
            # index table (the entries are indices into the VLINE
            # table).  The enclosing anim node, the active material
            # spec and the LOD travel with it; the Blender side builds
            # edge-only meshes per (carrier, material, LOD) bucket.
            if len(parts) >= 3:
                offset = _as_int(parts[1])
                count = _as_int(parts[2])
                if count % 2:
                    result.warnings.append(
                        f"Line {line_no}: LINES count {count} is not a "
                        "multiple of 2; trailing index ignored")
                    count -= 1
                if count > 0 and lod_index < 4:
                    attach_pending_companions()
                    mat_id = _current_material_id(not draw_enabled[0])
                    result.line_commands.append(LineCommand(
                        offset=offset, count=count, node=anim_tip,
                        mat_index=mat_id, lod=lod_index,
                        manip_index=(active_manip
                                     if active_manip is not None else -1),
                        vertex_indices=tuple(
                            indices[offset:offset + count]),
                    ))
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed LINES ignored")
        elif keyword == "ATTR_landing_gear":
            # 0.12.0 (B3): ATTR_landing_gear <x> <y> <z> <phi> <theta>
            # <psi> <gear_index> <wheel_index>.  The record is a
            # faithful text roundtrip (wheel Empty in Blender) — the
            # sim-side meaning of gear_index / wheel_index is
            # undocumented (DESIGN-0.12 §3.3), so the row stays
            # Partial until a real XP12.20 file proves it.
            if len(parts) >= 9:
                try:
                    vals = tuple(float(tok) for tok in parts[1:7])
                    gear_index = int(parts[7])
                    wheel_index = int(parts[8])
                except ValueError:
                    result.warnings.append(
                        f"Line {line_no}: malformed ATTR_landing_gear "
                        "ignored")
                else:
                    if lod_index < 4:
                        pos = (vals[0], vals[1], vals[2])
                        result.landing_gears.append(LandingGear(
                            position=pos,
                            direction=(vals[3], vals[4], vals[5]),
                            gear_index=gear_index,
                            wheel_index=wheel_index,
                            world_position_blender=_light_world_blender(*pos),
                            node=anim_tip,
                            lod=lod_index,
                        ))
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed ATTR_landing_gear ignored")
        elif keyword == "DECAL_LIB":
            # 0.12.0 (B4): reference-preserve — the .dcl contents are
            # never parsed (no published grammar).  Max 2 per the
            # Standard Shading Options doc.
            decal_path = line[len("DECAL_LIB"):].strip().strip('"')
            if decal_path:
                if len(result.decal_libs) >= 2:
                    result.warnings.append(
                        f"Line {line_no}: more than 2 DECAL_LIB lines; "
                        "extras ignored")
                else:
                    result.decal_libs.append(
                        normalize_texture_path(decal_path) or decal_path)
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed DECAL_LIB ignored")
        elif keyword in ("DECAL_PARAMS", "DECAL_PARAMS_PROJ") or keyword.startswith("NORMAL_DECAL_"):
            # 0.12.0 (B4): inline decal params are parsed + warned,
            # NOT re-exported (reconstructing 12-16 numeric params
            # into XP2B props is lossy busywork for a form no file
            # has ever used; DECAL_LIB is the common case).
            if not result.decal_verbatim_lines:
                result.warnings.append(
                    f"Line {line_no}: inline {keyword} preserved as "
                    "inspection data only; re-export drops it — use "
                    "DECAL_LIB")
            result.decal_verbatim_lines.append(line)
        elif keyword == "EMITTER":
            # 0.8.1: particle emitters carry no geometry, but their
            # positions are worth keeping (particles.obj is otherwise an
            # empty file).  Format: EMITTER <name> <x> <y> <z> <psi>
            # <the> <phi> [index].  0.10.0 (PARTICLE-DESIGN §5.2): the
            # direction and index roundtrip through XPlane2Blender, so
            # EMITTER is no longer counted as ignored.  Fewer than 8
            # words, or non-numeric angles, is a malformed line (warning,
            # no record); a non-integer 9th word keeps the record with
            # index=None (the line is still a valid emitter).
            if len(parts) >= 8:
                try:
                    direction = (float(parts[5]), float(parts[6]),
                                 float(parts[7]))
                except ValueError:
                    result.warnings.append(
                        f"Line {line_no}: malformed EMITTER ignored")
                    direction = None
                if direction is not None:
                    index = None
                    if len(parts) >= 9:
                        try:
                            parsed_index = int(parts[8])
                            if parsed_index >= 0:
                                index = parsed_index
                            else:
                                raise ValueError
                        except ValueError:
                            result.warnings.append(
                                f"Line {line_no}: malformed EMITTER index "
                                f"'{parts[8]}' ignored")
                    pos = (_as_float(parts[2]), _as_float(parts[3]),
                           _as_float(parts[4]))
                    if lod_index < 4:
                        result.emitters.append(Emitter(
                            name=parts[1],
                            position=pos,
                            direction=direction,
                            index=index,
                            world_position_blender=_light_world_blender(*pos),
                            node=anim_tip,
                            lod=lod_index,
                        ))
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed EMITTER ignored")
        elif keyword == "PARTICLE_SYSTEM":
            mark_ignored(keyword)
            if len(parts) >= 2:
                result.particle_system = parts[1]
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed PARTICLE_SYSTEM ignored")
        elif keyword == "MAGNET":
            # 0.10.0: VR/xpad snap points (ERROR-HUNT #2).  Format:
            # MAGNET <name> <type> <x> <y> <z> [phi theta psi] — 6
            # words minimum, 9 with all three angles.  Like EMITTER,
            # the position is read through the matrix stack (real lines
            # sit at local (0,0,0) inside ANIM_begin placement blocks —
            # the effective position is the pivot).  A magnet is
            # cockpit-only (XP2B errors unless the layer export type is
            # cockpit), so it marks the file as cockpit.
            if len(parts) >= 6:
                pos = (_as_float(parts[3]), _as_float(parts[4]),
                       _as_float(parts[5]))
                direction = (
                    _as_float(parts[6]) if len(parts) >= 7 else 0.0,
                    _as_float(parts[7]) if len(parts) >= 8 else 0.0,
                    _as_float(parts[8]) if len(parts) >= 9 else 0.0,
                )
                if lod_index < 4:
                    result.magnets.append(Magnet(
                        debug_name=parts[1],
                        magnet_type=parts[2],
                        position=pos,
                        direction=direction,
                        world_position_blender=_light_world_blender(*pos),
                        node=anim_tip,
                        lod=lod_index,
                    ))
                result.is_cockpit = True
                note_cockpit_source("magnet")
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed MAGNET ignored")
        elif keyword == "RAIN_scale":
            # 0.12.0 (C2).
            if len(parts) >= 2:
                result.rain_scale = _as_float(parts[1])
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed RAIN_scale ignored")
        elif keyword == "RAIN_friction":
            # 0.12.0 (C2): no XP2B support — emitted by the bundled
            # patch's header writer (DESIGN-0.12 §5.2).
            if len(parts) >= 2:
                result.rain_friction = parts[1]
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed RAIN_friction ignored")
        elif keyword == "THERMAL_texture":
            # 0.12.0 (C2).
            if len(parts) >= 2:
                result.thermal_texture = normalize_texture_path(
                    line[len("THERMAL_texture"):])
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed THERMAL_texture ignored")
        elif keyword == "THERMAL_source":
            # 0.12.0 (C2): the 1200 form (temp dataref, toggle
            # dataref) — no XP2B support, patch header writer.
            if len(parts) >= 3:
                result.thermal_sources.append((parts[1], parts[2]))
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed THERMAL_source ignored")
        elif keyword == "THERMAL_source2":
            # 0.12.0 (C2): the 12.1 form (heat dataref, on/off
            # dataref).  The spec form has two values; XP2B writes it
            # with an explicit 0-based index
            # (xplane_header.py:529-536:
            # ``THERMAL_source2 <i> <defrost_time> <dataref_on_off>``),
            # so a re-export re-parses with three values — the index
            # is stripped and (heat, on/off) is stored either way.
            # (A 2-token line whose first value parses as an int would
            # be ambiguous; a heat dataref is a dataref path, so this
            # does not occur in practice.)
            if len(parts) >= 3:
                if len(result.thermal_sources2) >= 4:
                    result.warnings.append(
                        f"Line {line_no}: more than 4 THERMAL_source2 "
                        "lines; extras ignored (XPlane2Blender has 4 "
                        "thermal source slots)")
                else:
                    heat, toggle = parts[1], parts[2]
                    if len(parts) >= 4:
                        try:
                            int(parts[1])
                        except ValueError:
                            pass
                        else:
                            heat, toggle = parts[2], parts[3]
                    result.thermal_sources2.append((heat, toggle))
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed THERMAL_source2 ignored")
        elif keyword == "WIPER_texture":
            # 0.12.0 (C2).
            if len(parts) >= 2:
                result.wiper_texture = normalize_texture_path(
                    line[len("WIPER_texture"):])
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed WIPER_texture ignored")
        elif keyword == "WIPER_param":
            # 0.12.0 (C2): per-wiper (dataref, start, end,
            # nominal_width); 1st line = 1st slot.
            if len(parts) >= 5:
                if len(result.wipers) >= 4:
                    result.warnings.append(
                        f"Line {line_no}: more than 4 WIPER_param lines; "
                        "extras ignored (XPlane2Blender has 4 wiper "
                        "slots)")
                else:
                    result.wipers.append((
                        parts[1], _as_float(parts[2]),
                        _as_float(parts[3]), _as_float(parts[4]),
                    ))
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed WIPER_param ignored")
        elif keyword == "SLOPE_LIMIT":
            # 0.12.0 (D1): min/max pitch/roll in degrees.
            if len(parts) >= 5:
                result.slope_limit = tuple(
                    _as_float(tok) for tok in parts[1:5])
            else:
                result.warnings.append(
                    f"Line {line_no}: malformed SLOPE_LIMIT ignored")
        elif keyword in ("REQUIRE_WET", "REQUIRE_DRY"):
            # 0.12.0 (D1).
            result.require_surface = (
                "wet" if keyword == "REQUIRE_WET" else "dry")
        elif keyword in ("smoke_black", "smoke_white"):
            # 0.12.0 (D3): deprecated, inoperative since XP 12.1.0
            # (Laminar removed the old particle system) — parse,
            # count, warn once, drop.
            result.smoke_lines += 1
            if result.smoke_lines == 1:
                result.warnings.append(
                    f"Line {line_no}: {keyword} is deprecated and "
                    "inoperative since X-Plane 12.1.0 — dropped on "
                    "re-export (nothing the sim does is lost)")
        elif keyword == "LOAD_CENTER":
            # 0.12.0 (C6): the OBJ syntax is undocumented; the .pol
            # form (lat lon size_m tex_size_px) is the only published
            # syntax.  A non-4-token line is kept raw for verbatim
            # patch emission.
            if len(parts) == 5:
                try:
                    result.load_center = tuple(
                        float(tok) for tok in parts[1:5])
                except ValueError:
                    result.load_center_raw = line[len("LOAD_CENTER"):].strip()
                    result.warnings.append(
                        f"Line {line_no}: malformed LOAD_CENTER kept "
                        "verbatim")
            else:
                result.load_center_raw = line[len("LOAD_CENTER"):].strip()
                result.warnings.append(
                    f"Line {line_no}: LOAD_CENTER with "
                    f"{len(parts) - 1} value(s) kept verbatim (the "
                    "4-token .pol form is the only published syntax)")
        elif _is_known_ignored(keyword):
            mark_ignored(keyword)
        else:
            unknown_counts[keyword] = unknown_counts.get(keyword, 0) + 1

    # 0.12.0 (B1): LOD range validation — warn, never fail the import
    # (XP2B errors at export, and the warning names the cause).
    if result.lods:
        if result.lods[0].near != 0:
            result.warnings.append(
                f"first ATTR_LOD near is {result.lods[0].near:g}; the "
                "spec requires the first LOD near to be 0")
        _additive = all(lod.near == 0 for lod in result.lods)
        for _lod in result.lods:
            if _lod.near == _lod.far:
                result.warnings.append(
                    f"ATTR_LOD {_lod.near:g} {_lod.far:g} has near == "
                    "far; the spec forbids it")
        for _a, _b in zip(result.lods, result.lods[1:]):
            if not _additive and _b.near != _a.far:
                result.warnings.append(
                    f"selective LOD ranges {_a.near:g}-{_a.far:g} and "
                    f"{_b.near:g}-{_b.far:g} do not meet exactly (no "
                    "overlaps/gaps allowed)")
            if _b.far <= _a.far:
                result.warnings.append(
                    f"LOD far values must increase: {_a.far:g} then "
                    f"{_b.far:g}")
        # Hard polygons are not allowed outside the first LOD (spec
        # L689); XP2B does not enforce it, the sim does.  (material_specs
        # is the local list here — result.material_specs is only
        # assigned after this block.)
        if any(result.lod_tri[_tri] > 0
               and material_specs[int(_spec_idx)].hard_surface
               for _tri, _spec_idx in enumerate(result.face_materials)
               if _tri < len(result.lod_tri)):
            result.warnings.append(
                "hard-surface triangles in a secondary LOD; the spec "
                "forbids hard polygons outside the first LOD")
    # 0.12.0 (C4): TEXTURE_NORMAL together with any TEXTURE_MAP
    # errors the export in XP2B — warn; the importer prefers the
    # XP12 TEXTURE_MAP form (see _configure_export_compatibility).
    if result.has_texture_normal and result.has_texture_map:
        result.warnings.append(
            "TEXTURE_NORMAL co-occurs with TEXTURE_MAP; XPlane2Blender "
            "errors the export on that combination, so the re-export "
            "prefers TEXTURE_MAP and drops TEXTURE_NORMAL")

    # 0.11.0 (DESIGN-0.11 A2/A4/A5/A6/A7/A8): co-occurrence warnings.
    # XP2B's per-material validation rejects some combinations outright
    # (draped + hard surface / light level / poly_os / solid_camera;
    # hard + panel/draped; draped in an aircraft/cockpit file), and
    # drops others silently (layer_group_draped without a scenery
    # export, TILTED under cockpit, shadow on panel materials).  One
    # warning per condition, not per batch.
    _specs = material_specs
    _any_hard = any(s.hard_surface for s in _specs)
    _any_draped = any(s.draped for s in _specs)
    _any_panel = any(s.cockpit_mode for s in _specs)
    _any_poly_os = any(s.poly_os > 0 for s in _specs)
    _any_solid = any(s.solid_camera for s in _specs)
    if _any_hard:
        result.warnings.append(
            "ATTR_hard is scenery-only per the OBJ8 spec; preserved on "
            "re-export, but X-Plane forbids hard surfaces in "
            "plugin/aircraft objects")
    if _any_hard and _any_panel:
        result.warnings.append(
            "ATTR_hard co-occurs with a cockpit panel material; "
            "XPlane2Blender validation fails the whole export for "
            "panel/draped materials with a hard surface")
    if _any_hard and _any_draped:
        result.warnings.append(
            "ATTR_hard co-occurs with ATTR_draped; XPlane2Blender "
            "validation requires surfaceType none for draped materials")
    if _any_draped and result.is_cockpit:
        result.warnings.append(
            "ATTR_draped co-occurs with cockpit content; draped batches "
            "fail XPlane2Blender validation under an aircraft/cockpit "
            "export type")
    if _any_draped and _any_poly_os:
        result.warnings.append(
            "ATTR_poly_os co-occurs with ATTR_draped; XPlane2Blender "
            "validation forbids poly_os > 0 on draped materials")
    if _any_draped and result.light_levels:
        result.warnings.append(
            "ATTR_light_level co-occurs with ATTR_draped; XPlane2Blender "
            "validation forbids a light-level override on draped "
            "materials")
    if _any_draped and _any_solid:
        result.warnings.append(
            "ATTR_solid_camera co-occurs with ATTR_draped; XPlane2Blender "
            "validation forbids solid_camera on draped materials")
    if result.layer_group_draped and not _any_draped:
        result.warnings.append(
            "ATTR_layer_group_draped is parsed but XPlane2Blender only "
            "writes it for non-aircraft/cockpit exports; it is dropped "
            "on re-export unless the file also has draped geometry")
    if result.tilted and result.is_cockpit:
        result.warnings.append(
            "TILTED co-occurs with cockpit content; XPlane2Blender "
            "drops TILTED under a cockpit export type")
    if _any_panel and any(not s.shadow_local for s in _specs
                          if s.cockpit_mode):
        result.warnings.append(
            "ATTR_no_shadow on a cockpit panel material is dropped by "
            "XPlane2Blender (shadow lines are never written for "
            "panel/device materials)")

    if global_no_shadow:
        # 0.11.0 (T5): GLOBAL_no_shadow is a header line, so it covers
        # batches emitted before it was seen as well as after.
        for _spec in material_specs:
            _spec.shadow_local = False

    # 0.11.0 (DESIGN-0.11 A13 recognition): a source file containing
    # ANIM_begin + one static ANIM_rotate + one light is orientation,
    # not an animated node.  For each light, walk the enclosing static
    # nodes up to the first non-static ancestor; when the chain is
    # rotation-only (exactly one static rotate, no translation), owns
    # no triangle batch, and holds exactly one light, fold the chain
    # rotation into the light (Blender space) so the re-export does
    # not re-emit the autocorrect rotate.  Anything else stays a real
    # node: the light keeps default orientation and XP2B may re-emit
    # the rotate (stable, idempotent text).
    if animated_mode and result.lights:
        _chains: Dict[Tuple[int, ...], List[int]] = {}
        for _li, _rec in enumerate(result.lights):
            _chain: List[int] = []
            _idx = _rec.node
            while (0 < _idx < len(result.anim_nodes)
                   and result.anim_nodes[_idx].kind == "static"):
                _chain.append(_idx)
                _parent = result.anim_nodes[_idx].parent
                _idx = _parent if _parent is not None else 0
            if _chain:
                _chains.setdefault(tuple(_chain), []).append(_li)
        for _chain, _light_indices in _chains.items():
            if len(_light_indices) != 1:
                continue
            _rotations = 0
            _ok = True
            _prod = IDENTITY
            for _idx in reversed(_chain):  # outermost first
                _node = result.anim_nodes[_idx]
                if _node.tri_count != 0:
                    _ok = False
                    break
                _m = _node.static_matrix
                if _m is None:
                    continue
                if (abs(_m[3]) > 1e-12 or abs(_m[7]) > 1e-12
                        or abs(_m[11]) > 1e-12):
                    _ok = False  # translation in the chain: a real node
                    break
                _rot = (
                    abs(_m[0] - 1.0) > 1e-9 or abs(_m[5] - 1.0) > 1e-9
                    or abs(_m[10] - 1.0) > 1e-9 or abs(_m[1]) > 1e-9
                    or abs(_m[2]) > 1e-9 or abs(_m[4]) > 1e-9
                    or abs(_m[6]) > 1e-9 or abs(_m[8]) > 1e-9
                    or abs(_m[9]) > 1e-9
                )
                if _rot:
                    _rotations += 1
                _prod = mat_mul(_prod, _m)
            if _ok and _rotations == 1:
                result.lights[_light_indices[0]].static_orientation = (
                    mat_to_blender(_prod))

    result.vertex_count = len(vts)
    result.index_count = len(indices)
    result.material_specs = material_specs
    result.face_materials = face_materials
    if cd_preserved:
        # 0.14.1 (Fix A): one summary warning, not one per line — a lights
        # file can carry 54 such intensities.
        result.warnings.append(
            f"{cd_preserved} LIGHT_PARAM intensit"
            f"{'y' if cd_preserved == 1 else 'ies'} carried an XP12 "
            "photometric 'cd' (candela) suffix; the suffix is preserved "
            "in the light record and restored on re-export by the "
            "XP2B patch hook (P13), which strips it only for "
            "XPlane2Blender's own float() validation")
    if progress is not None:
        progress(total_lines, total_lines)
    if not material_specs:
        # Keep at least one material slot for a valid Blender mesh when the
        # file had no geometry state at all (normally rejected by the caller).
        material_specs.append(MaterialSpec(index=0, base_texture=base_tex,
                                           lit_texture=lit_tex, normal_texture=normal_tex,
                                           gloss_texture=gloss_tex,
                                           map_normal_texture=map_normal_tex,
                                           material_gloss_texture=material_gloss_tex))
        result.material_specs = material_specs
    return result


# ---------------------------------------------------------------------------
# .ACF parsing (0.8.0) — whole-aircraft import
def hidden_triangle_warning(visible_triangles: int,
                            hidden_triangles: int) -> Optional[str]:
    """Warning when almost everything in a file is hidden geometry (0.9.0).

    The 0.8.1 auto-retry in .acf mode only fires on total failure (0
    importable triangles), so a file like the plain Cessna 172SP cockpit
    (4 visible + 6,556 hidden triangles) imports with almost nothing and
    no hint.  Warn when the visible count is small, the hidden count is
    large, and hidden geometry dominates what was kept — in both
    single-OBJ and .acf reports.  Returns None when there is nothing to
    warn about.  Pure function (no Blender) so the parser tests cover it.

    0.10.0: callers pass VISIBLE triangles (emitted minus emitted
    hidden) and TOTAL hidden triangles (skipped hidden plus emitted
    hidden, i.e. including click-spots imported as no-draw).  Second
    rule (0.10.0): also warn when hidden geometry is large in absolute
    terms and outnumbers the visible geometry — the 0.9.0 rule missed
    MD80 (641 visible + 8,796 hidden), B738 (570 + 6,963) and B747
    (372 + 11,190) because their visible counts were above 100.
    """
    visible = int(visible_triangles)
    hidden = int(hidden_triangles)
    if visible < 100 and hidden > 100 and hidden > 10 * max(visible, 1):
        return (
            f"only {visible} visible triangle{'s' if visible != 1 else ''} "
            f"but {hidden} hidden (ATTR_draw_disable) triangles — enable "
            "'Include Hidden Geometry' to import them"
        )
    if hidden > 1000 and hidden > visible:
        return (
            f"only {visible} visible triangle{'s' if visible != 1 else ''} "
            f"but {hidden} hidden (ATTR_draw_disable) triangles — enable "
            "'Include Hidden Geometry' to import them"
        )
    return None


def should_retry_hidden(visible_triangles: int,
                        hidden_triangles: int) -> bool:
    """A12 retry trigger (0.11.0, DESIGN-0.11 A12): rule 1 only, computed
    on TOTAL hidden triangles (skipped + already-emitted hidden, the
    same ``hidden`` the warning callers pass).  Rule 2 of
    hidden_triangle_warning would misfire on legitimate cockpits
    (B738/B747/MD-80 have hundreds of visible triangles plus 7-11k
    hidden ones); this trigger fires only for the plain C172SP cockpit
    (4 visible + 6,556 total hidden) in the validation set.

    Correction to the spec (measured 2026-12-25): DESIGN-0.11 A12
    says \"skipped 6,556\" for that file, but the parser's real
    skipped count is 20 — 6,536 of the 6,556 hidden triangles are
    already emitted (they carry manipulators / click-spots) and only
    20 are skipped.  Rule 1 on SKIPPED therefore fires for nothing in
    the validation set; rule 1 on TOTAL hidden fires exactly for the
    plain C172SP cockpit (B738/B747/MD-80 have 372-641 visible, so
    they still do not fire).  The retry adds the 20 skipped triangles
    (6,540 -> 6,560 emitted) — small, but they are the only triangles
    the first pass dropped entirely.  Pure function so the parser
    tests cover it.
    """
    visible = int(visible_triangles)
    hidden = int(hidden_triangles)
    return (visible < 100 and hidden > 100
            and hidden > 10 * max(visible, 1))


# ---------------------------------------------------------------------------
# X-Plane 10+ .acf files are text property lists (see ACF-STUDY.md):
#   I / 1100 Version / ACF / PROPERTIES_BEGIN ... PROPERTIES_END
# One property per line: ``P <key> <value>``.  Attached OBJs live under
# ``_obja/<slot>/``; slots are written alphabetically by Plane Maker, so
# they must be sorted numerically.  This parser is pure (no bpy) and never
# aborts on a missing file: missing entries are collected for the report.

ACF_FLAG_PREFILL = 256        # bit 8: prefill (mask geometry)
ACF_FLAG_WRECKAGE = 512       # bit 9: wreckage (drawn only when destroyed)
ACF_FLAG_COCKPIT_INN = 2048   # bit 11: cockpit object, interior view
ACF_FLAG_COCKPIT_OUT = 4096   # bit 12: cockpit object, exterior view
ACF_COCKPIT_BITS = ACF_FLAG_COCKPIT_INN | ACF_FLAG_COCKPIT_OUT

# .acf sections with no OBJ equivalent, reported explicitly (never silently
# claimed): section -> (count key suffix, label for the import report).
ACF_IGNORED_SECTIONS = {
    "_lite": "sim lights",
    "_part": "aero body grids",
    "_wing": "parametric wings",
    "_gear": "landing-gear flight-model data",
    "_prop": "propellers",
    "_engn": "engines",
    "_cgpt": "fuel tanks / CG points",
    "_door": "doors",
    "_slid": "sliders",
}


@dataclass
class AcfLight:
    """One aircraft-level light from an .acf ``_lite/<i>/`` entry (0.8.1).

    These are NOT the OBJ-level ``LIGHT_PARAM`` lights (those live in
    ``lights.obj`` and already import): they belong to the .acf itself —
    there is no OBJ to export them back into, so they import as
    reference-only Blender lights (see blender_import).  ``position`` is
    the reference-point offset in feet, A-space (x right, y up, z aft);
    ``rotation`` is (the, psi, phi) in degrees; ``width`` the beam width
    in degrees (0 when the light has none); ``dist`` the range in feet;
    ``hide`` the Plane Maker hide flag; ``part`` the attached part (-1 =
    aircraft-level); ``is_internal`` the raw flag value.
    """

    index: int
    lite_type: str = ""
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rgb: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    width: float = 0.0
    dist: float = 0.0
    hide: int = 0
    part: int = -1
    is_internal: int = 0


@dataclass
class AcfSlot:
    """One attached OBJ of an .acf file (``_obja/<slot>/``).

    ``offset`` is the reference-point offset in feet, A-space (x right,
    y up, z aft); ``rotation`` is (the, psi, phi) in degrees (pitch,
    heading, roll).  ``resolved_path`` is None when the file is missing
    on disk.  ``hide_dataref`` is the optional ``_obj_hide_dataref``
    string ("").  ``raw_path`` is kept verbatim — never "corrected"
    (C172 slot 6 is literally ``cocke.obj``, a real file).
    """

    slot: int
    raw_path: str
    resolved_path: Optional[str] = None
    flags: int = 0
    part: int = -1
    offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    hide_dataref: str = ""

    @property
    def is_cockpit(self) -> bool:
        return bool(self.flags & ACF_COCKPIT_BITS)

    @property
    def is_wreckage(self) -> bool:
        return bool(self.flags & ACF_FLAG_WRECKAGE)

    @property
    def is_prefill(self) -> bool:
        return bool(self.flags & ACF_FLAG_PREFILL)


@dataclass
class ParsedAcf:
    """Result of :func:`parse_acf`.

    ``slots`` holds every slot in numeric order (including duplicates and
    missing files); :meth:`unique_slots` dedupes by normcased resolved
    path, keeping the lowest slot.  ``missing`` lists the raw paths that
    resolved nowhere (deduped, in slot order).  ``unreferenced`` lists
    the *.obj files under the aircraft folder that no slot points at
    (0.14.1, FIX-B).  ``section_counts`` holds the declared
    ``P <section>/count`` values that were present in the file (only
    sections that exist in the file are keys).
    """

    path: str
    slots: List[AcfSlot] = field(default_factory=list)
    count_declared: Optional[int] = None
    missing: List[str] = field(default_factory=list)
    # 0.14.1 (FIX-B): absolute paths of *.obj files found anywhere
    # under the aircraft folder that no .acf slot references (the
    # F-14's F-14D_hud_image.obj — a legacy HUD quad X-Plane 12 never
    # loads, but which still ships in the aircraft folder).  Sorted,
    # absolute, deduped against the resolved slot paths.  The .acf
    # operator imports them anyway so the roundtrip is complete.
    unreferenced: List[str] = field(default_factory=list)
    skipped_non_obj: List[str] = field(default_factory=list)
    section_counts: Dict[str, int] = field(default_factory=dict)
    lights: List[AcfLight] = field(default_factory=list)
    has_panel_3d: bool = False
    has_panel_2d: bool = False
    warnings: List[str] = field(default_factory=list)
    # 0.13.0: the aircraft's centre of gravity in feet, in the
    # authoring-point frame (``acf/_cgY``, ``acf/_cgZ``; X is the middle
    # of ``acf/_cgX_lft`` / ``acf/_cgX_rgt``, 0.0 when both are absent).
    # None when the file carries no CG keys at all — the _vrconfig.txt
    # origin then falls back to "coordinates used as they are".
    cg: Optional[Tuple[float, float, float]] = None

    @property
    def unique_slots(self) -> List[AcfSlot]:
        """One slot per distinct resolved file, lowest slot first."""
        seen = set()
        out = []
        for slot in self.slots:
            if slot.resolved_path is None:
                continue
            key = os.path.normcase(os.path.normpath(slot.resolved_path))
            if key in seen:
                continue
            seen.add(key)
            out.append(slot)
        return out

    def slots_for_path(self, resolved_path: str) -> List[AcfSlot]:
        """Every slot pointing at one resolved file (dedupe bookkeeping)."""
        key = os.path.normcase(os.path.normpath(resolved_path))
        return [
            slot for slot in self.slots
            if slot.resolved_path is not None
            and os.path.normcase(os.path.normpath(slot.resolved_path)) == key
        ]

    def combined_flags(self, resolved_path: str) -> int:
        """Bitwise OR of every slot's flags for one resolved file."""
        flags = 0
        for slot in self.slots_for_path(resolved_path):
            flags |= slot.flags
        return flags


def _acf_unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("\"", "'"):
        return value[1:-1]
    return value


def _find_case_insensitive(base_dir: str, rel_path: str,
                           cache: Dict[str, Optional[Dict[str, str]]]
                           ) -> Optional[str]:
    """Resolve ``rel_path`` under ``base_dir`` ignoring filename case.

    X-Plane on Windows resolves ``Wings.obj`` against ``wings.obj`` on
    disk; on a case-sensitive filesystem that lookup fails.  Walk the
    path component by component, matching each against the real directory
    listing (cached per directory).  Returns the real path, or None.
    """
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p not in ("", ".")]
    current = base_dir
    for part in parts:
        if part == "..":
            current = os.path.dirname(current)
            continue
        listing = cache.get(current)
        if listing is None:
            try:
                listing = {name.lower(): name for name in os.listdir(current)}
            except OSError:
                listing = {}
            cache[current] = listing
        real = listing.get(part.lower())
        if real is None:
            return None
        current = os.path.join(current, real)
    return current if os.path.isfile(current) else None


def _resolve_acf_obj_path(aircraft_dir: str, raw_path: str) -> Optional[str]:
    """Resolve one .acf attached-OBJ path the way X-Plane does (0.8.1).

    Order: (1) the stored string verbatim against the aircraft folder,
    then its ``objects/`` subfolder, with ``..``/``.`` segments
    normalised (so ``../Cessna_172SP_G1000_cockpit.obj`` finds the file
    in the aircraft folder via ``objects/..``); (2) the bare filename in
    the aircraft folder, then in ``objects/`` (Plane Maker sometimes
    writes a path that only matches by filename); (3) a case-insensitive
    match in both folders (``Wings.obj`` vs ``wings.obj`` on disk, as on
    Windows).  Returns the absolute path, or None.
    """
    norm = raw_path.replace("\\", "/")
    for base in (aircraft_dir, os.path.join(aircraft_dir, "objects")):
        candidate = os.path.normpath(os.path.join(base, norm))
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    bare = os.path.basename(norm)
    if bare and bare != norm:
        for base in (aircraft_dir, os.path.join(aircraft_dir, "objects")):
            candidate = os.path.join(base, bare)
            if os.path.isfile(candidate):
                return os.path.abspath(candidate)
    cache: Dict[str, Optional[Dict[str, str]]] = {}
    for base in (aircraft_dir, os.path.join(aircraft_dir, "objects")):
        found = _find_case_insensitive(base, norm, cache)
        if found is not None:
            return os.path.abspath(found)
        if bare and bare != norm:
            found = _find_case_insensitive(base, bare, cache)
            if found is not None:
                return os.path.abspath(found)
    return None


def parse_acf(path: str) -> ParsedAcf:
    """Parse an X-Plane .acf file's attached-object list (pure function).

    Reads ``_obja/<slot>/_v10_att_file_stl`` (path), ``_obj_flags``,
    ``_v10_att_part``, ``_v10_att_x/y/z_acf_prt_ref`` (feet),
    ``_v10_att_the/psi/phi_ref`` (degrees) and the optional
    ``_obj_hide_dataref``.  Also reads the aircraft-level ``_lite`` lights
    (type, rgb, position, direction, width, range) into
    ``ParsedAcf.lights`` and the centre of gravity (``acf/_cgY``,
    ``acf/_cgZ``, ``acf/_cgX_lft``/``acf/_cgX_rgt``) into
    ``ParsedAcf.cg`` (feet, authoring-point frame; None when the file
    carries no CG keys at all).  Paths resolve with
    :func:`_resolve_acf_obj_path` (verbatim, then bare filename, then
    case-insensitive).  Missing files are collected in ``missing``
    (never fatal).  Binary .acf files (NUL byte in the first 1024 bytes)
    are rejected.
    """
    path = os.path.abspath(path)
    with open(path, "rb") as handle:
        raw = handle.read()
    if b"\x00" in raw[:1024]:
        raise XPlaneObjError(
            "This is a binary .acf file (X-Plane 9 or older) and cannot be "
            "read as text. Only text .acf files (X-Plane 10+) are supported."
        )
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    del raw

    result = ParsedAcf(path=path)
    aircraft_dir = os.path.dirname(path)
    fields: Dict[int, Dict[str, str]] = {}
    lite_fields: Dict[int, Dict[str, str]] = {}
    cg_fields: Dict[str, float] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line[0] in ("#", ";"):
            continue
        if line == "PANEL_3D_BEGIN":
            result.has_panel_3d = True
            continue
        if line == "PANEL_2D_BEGIN":
            result.has_panel_2d = True
            continue
        if not line.startswith("P ") and not line.startswith("P\t"):
            continue
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        key = parts[1]
        value = _acf_unquote(parts[2]) if len(parts) > 2 else ""
        if key in ("acf/_cgY", "acf/_cgZ", "acf/_cgX_lft", "acf/_cgX_rgt"):
            # 0.13.0: the CG (feet, authoring-point frame) — the origin
            # a _vrconfig.txt measures from unless it sets REF_POINT_ACF.
            # A non-numeric value is ignored, like an absent key.
            try:
                cg_fields[key] = float(value)
            except ValueError:
                pass
            continue
        if key == "_obja/count":
            result.count_declared = _as_int(value)
            continue
        count_match = re.match(r"^(_[a-z0-9]+)/count$", key)
        if count_match and count_match.group(1) in ACF_IGNORED_SECTIONS:
            result.section_counts[count_match.group(1)] = _as_int(value)
            continue
        slot_match = re.match(r"^_obja/(\d+)/(.+)$", key)
        if slot_match:
            slot = int(slot_match.group(1))
            fields.setdefault(slot, {})[slot_match.group(2)] = value
            continue
        lite_match = re.match(r"^_lite/(\d+)/(.+)$", key)
        if lite_match:
            lite_index = int(lite_match.group(1))
            lite_fields.setdefault(lite_index, {})[lite_match.group(2)] = value

    # 0.13.0: CG from the top-level keys (feet, authoring-point frame).
    # X is the middle of the _cgX_lft/_cgX_rgt range, 0.0 when both are
    # absent; the CG is None when the file carries neither _cgY nor _cgZ
    # (a hand-written .acf, or a shape we do not know).
    if "acf/_cgY" in cg_fields or "acf/_cgZ" in cg_fields:
        cg_x = 0.0
        if "acf/_cgX_lft" in cg_fields and "acf/_cgX_rgt" in cg_fields:
            cg_x = (cg_fields["acf/_cgX_lft"]
                    + cg_fields["acf/_cgX_rgt"]) / 2.0
        result.cg = (cg_x, cg_fields.get("acf/_cgY", 0.0),
                     cg_fields.get("acf/_cgZ", 0.0))

    for lite_index in sorted(lite_fields):
        entry = lite_fields[lite_index]
        result.lights.append(AcfLight(
            index=lite_index,
            lite_type=entry.get("_lite_type", ""),
            position=(
                _as_float(entry.get("_v10_att_x_acf_prt_ref", "0")),
                _as_float(entry.get("_v10_att_y_acf_prt_ref", "0")),
                _as_float(entry.get("_v10_att_z_acf_prt_ref", "0")),
            ),
            rotation=(
                _as_float(entry.get("_v10_att_the_ref", "0")),
                _as_float(entry.get("_v10_att_psi_ref", "0")),
                _as_float(entry.get("_v10_att_phi_ref", "0")),
            ),
            rgb=(
                _as_float(entry.get("_rgb/0", "1")),
                _as_float(entry.get("_rgb/1", "1")),
                _as_float(entry.get("_rgb/2", "1")),
            ),
            width=_as_float(entry.get("_width", "0")),
            dist=_as_float(entry.get("_dist", "0")),
            hide=_as_int(entry.get("_hide", "0")),
            part=_as_int(entry.get("_v10_att_part", "-1"), -1),
            is_internal=_as_int(entry.get("_v10_is_internal", "0")),
        ))

    for slot_no in sorted(fields):
        entry = fields[slot_no]
        raw_path = entry.get("_v10_att_file_stl", "").strip()
        if not raw_path:
            result.warnings.append(
                f"slot {slot_no}: no _v10_att_file_stl; skipped")
            continue
        if not raw_path.lower().endswith(".obj"):
            result.skipped_non_obj.append(raw_path)
            continue
        slot = AcfSlot(
            slot=slot_no,
            raw_path=raw_path,
            flags=_as_int(entry.get("_obj_flags", "0")),
            part=_as_int(entry.get("_v10_att_part", "-1"), -1),
            offset=(
                _as_float(entry.get("_v10_att_x_acf_prt_ref", "0")),
                _as_float(entry.get("_v10_att_y_acf_prt_ref", "0")),
                _as_float(entry.get("_v10_att_z_acf_prt_ref", "0")),
            ),
            rotation=(
                _as_float(entry.get("_v10_att_the_ref", "0")),
                _as_float(entry.get("_v10_att_psi_ref", "0")),
                _as_float(entry.get("_v10_att_phi_ref", "0")),
            ),
            hide_dataref=entry.get("_obj_hide_dataref", ""),
        )
        # Path resolution (0.8.1): verbatim, then bare filename, then
        # case-insensitive — see _resolve_acf_obj_path.
        slot.resolved_path = _resolve_acf_obj_path(aircraft_dir, raw_path)
        if slot.resolved_path is None:
            if os.path.normcase(raw_path) not in [
                    os.path.normcase(m) for m in result.missing]:
                result.missing.append(raw_path)
        result.slots.append(slot)

    if (result.count_declared is not None
            and result.count_declared != len(result.slots)):
        result.warnings.append(
            f"_obja/count declares {result.count_declared} objects, "
            f"but {len(result.slots)} slots with a file were found")

    # 0.14.1 (FIX-B): unreferenced OBJs in the aircraft folder.
    # X-Plane loads only what the .acf lists, so these files never
    # reach the sim — but they ship in the aircraft folder, and a
    # whole-aircraft import that silently drops them exports an
    # incomplete aircraft.  Walk the aircraft folder (skipping
    # dot-directories) and keep every *.obj no slot resolved to.
    referenced = {
        os.path.normcase(os.path.normpath(slot.resolved_path))
        for slot in result.slots if slot.resolved_path is not None
    }
    found_unreferenced = []
    for dirpath, dirnames, filenames in os.walk(aircraft_dir):
        dirnames[:] = sorted(d for d in dirnames
                             if not d.startswith("."))
        for filename in sorted(filenames):
            if not filename.lower().endswith(".obj"):
                continue
            candidate = os.path.abspath(
                os.path.join(dirpath, filename))
            if os.path.normcase(os.path.normpath(candidate)) \
                    not in referenced:
                found_unreferenced.append(candidate)
    result.unreferenced = found_unreferenced
    return result


def acf_offset_matrix(x: float, y: float, z: float,
                      the: float, psi: float, phi: float) -> Tuple[float, ...]:
    """Blender-space (metres) placement matrix for one .acf slot offset.

    The offset is feet in aircraft axes (x right, y up, z aft), which
    share the OBJ axes and differ only by units — so the translation
    converts by x0.3048 only, then by the axis map (x, -z, y) at the
    Blender boundary.  Rotation is ``Rx(the) @ Ry(psi) @ Rz(phi)`` in
    aircraft axes, conjugated into Blender space by the axis matrix
    (ACF-STUDY.md §5.2).  Do NOT reuse the ``_part`` body matrix
    (``Ry(-psi) @ Rx(the) @ Rz(-phi)``) — different convention.
    Returns a row-major 4x4 tuple; invert with :func:`mat_inverse_rigid`.
    """
    rotation = mat_mul(
        mat_rotation((1.0, 0.0, 0.0), the),
        mat_mul(mat_rotation((0.0, 1.0, 0.0), psi),
                mat_rotation((0.0, 0.0, 1.0), phi)),
    )
    rotation_bl = mat_to_blender(rotation)
    tx, ty, tz = x * 0.3048, y * 0.3048, z * 0.3048
    # Axis map (x, y, z) -> (x, -z, y) applied to the translation.
    tbl = (tx, -tz, ty)
    return (
        rotation_bl[0], rotation_bl[1], rotation_bl[2], tbl[0],
        rotation_bl[4], rotation_bl[5], rotation_bl[6], tbl[1],
        rotation_bl[8], rotation_bl[9], rotation_bl[10], tbl[2],
        0.0, 0.0, 0.0, 1.0,
    )


# ---------------------------------------------------------------------------
# Automatic identification (0.8.0) — pure detection, no bpy
# ---------------------------------------------------------------------------

# Basename tokens that signal a cockpit file (token *starts with* the word,
# so "cockpit2" and "panelback" match).  Folder path is deliberately NOT a
# signal (C90B_CTL32.obj lives in C90B_instruments/ and is aircraft).
_COCKPIT_FILENAME_WORDS = ("cockpit", "panel", "instrument", "gauge", "pedestal")


@dataclass
class DetectionResult:
    """Outcome of :func:`_detect_import_settings` (pure, unit-testable).

    ``rig`` / ``cockpit`` / ``pose`` are the decisions; ``signals`` names
    the evidence for each (one string per decision, human-readable);
    ``warnings`` holds the weak-signal / surprise notes for the report.
    The count fields are the evidence behind the signals; ``light_levels``
    counts distinct levels (v1, v2, dataref, brightness), not records.
    """

    rig: bool
    cockpit: bool
    pose: str  # "native" (rig) | "parked" (static)
    signals: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    keyed_nodes: int = 0
    visibility_nodes: int = 0
    visibility_rules: int = 0
    lights: int = 0
    manipulators: int = 0
    light_levels: int = 0
    emitters: int = 0


def _detect_import_settings(parsed: ParsedObj, filepath: str,
                            acf_flags: Optional[int] = None) -> DetectionResult:
    """Decide rig/static, cockpit/aircraft and pose from a parsed OBJ.

    Pure function (no bpy): every signal comes from the detection parse
    (``collect_animations=True``, ``native_rest=True``) plus the file
    basename, with ``acf_flags`` (an .acf slot's ``_obj_flags``) as the
    Tier-0 cockpit signal when an .acf context exists.  See
    DETECTION-DESIGN.md D1–D5: rig whenever the file holds anything
    static mode would drop (keyed animation, hide/show, manipulators,
    lights, light levels); cockpit whenever any cockpit signal is
    present, because a wrong ``cockpit`` label costs nothing on re-export
    while a wrong ``aircraft`` label silently drops manipulators and
    cockpit attributes.
    """
    keyed = [n for n in parsed.anim_nodes
             if n.kind in ("keyed_trans", "keyed_rot")]
    vis_nodes = [n for n in parsed.anim_nodes if n.kind == "visibility"]
    vis_rules = sum(len(n.visibility) for n in vis_nodes)
    n_lights = len(parsed.lights)
    n_manips = len(parsed.manipulators)
    # Light levels are counted distinct (v1, v2, dataref, brightness): a
    # file writes the same level once per batch it applies to (SF-50
    # wing.obj: 6 records, 3 distinct levels), and the design's expected
    # outcomes count distinct levels.
    n_levels = len({
        (round(level.v1, 4), round(level.v2, 4), level.dataref,
         round(level.brightness, 4) if level.brightness is not None else None)
        for level in parsed.light_levels
    })

    # ---- D1: rig vs static ----------------------------------------------
    rig_reasons: List[str] = []
    if keyed:
        rig_reasons.append(
            f"{len(keyed)} keyed node{'s' if len(keyed) != 1 else ''}")
    if vis_rules:
        rig_reasons.append(
            f"{vis_rules} show/hide rule{'s' if vis_rules != 1 else ''}")
    if n_manips:
        rig_reasons.append(
            f"{n_manips} manipulator{'s' if n_manips != 1 else ''}")
    if n_lights:
        rig_reasons.append(
            f"{n_lights} light{'s' if n_lights != 1 else ''}")
    if n_levels:
        rig_reasons.append(
            f"{n_levels} light level{'s' if n_levels != 1 else ''}")
    # 0.8.1: particle emitters are animation-tree content with no
    # geometry at all — static mode would drop the whole file, so they
    # are a rig signal (the rig imports them as marker Empties).
    n_emitters = len(parsed.emitters)
    if n_emitters:
        rig_reasons.append(
            f"{n_emitters} particle emitter{'s' if n_emitters != 1 else ''}")
    rig = bool(rig_reasons)

    # ---- D2: cockpit vs aircraft ----------------------------------------
    cockpit = False
    cockpit_reason = "no cockpit signal"
    filename_only = False
    stem = os.path.splitext(os.path.basename(filepath))[0]
    stem_lower = stem.lower()
    tokens = [t for t in re.split(r"[_\-. ]+", stem_lower) if t]
    filename_hit = next(
        (word for word in _COCKPIT_FILENAME_WORDS
         if any(tok.startswith(word) for tok in tokens)), None)
    # Texture corroboration: a cockpit/panel texture stem, or a LIT map.
    base_tex = ""
    has_lit = False
    for spec in parsed.material_specs:
        if spec.base_texture and not base_tex:
            base_tex = spec.base_texture
        if spec.lit_texture:
            has_lit = True
    tex_stem = os.path.splitext(os.path.basename(base_tex or ""))[0].lower()
    tex_corroborates = (
        any(word in tex_stem for word in ("cockpit", "panel")) or has_lit)
    if acf_flags is not None and (acf_flags & ACF_COCKPIT_BITS):
        cockpit = True
        which = []
        if acf_flags & ACF_FLAG_COCKPIT_INN:
            which.append("INN")
        if acf_flags & ACF_FLAG_COCKPIT_OUT:
            which.append("OUT")
        cockpit_reason = "ACF slot flags (cockpit " + "/".join(which) + ")"
    elif parsed.is_cockpit:
        cockpit = True
        parts = []
        for source in parsed.cockpit_sources:
            if source == "manipulator":
                parts.append(f"{n_manips} manipulator(s)")
            else:
                parts.append(source)
        cockpit_reason = " + ".join(parts) if parts else "cockpit content"
    elif filename_hit is not None:
        cockpit = True
        filename_only = True
        if tex_corroborates and base_tex:
            cockpit_reason = (
                f"filename '{stem}' + TEXTURE "
                f"'{os.path.basename(base_tex)}'")
        else:
            cockpit_reason = f"filename '{stem}'"

    signals: List[str] = []
    if rig:
        signals.append("rig: " + ", ".join(rig_reasons))
    else:
        signals.append("static: no keyed animation, hide/show, "
                       "manipulators, lights or light levels")
    signals.append(f"{'cockpit' if cockpit else 'aircraft'} layer: "
                   f"{cockpit_reason}")
    if n_lights:
        signals.append(f"{n_lights} light(s)")
    if n_manips:
        signals.append(f"{n_manips} manipulator(s)")
    if n_levels:
        signals.append(f"{n_levels} light level(s)")

    warnings: List[str] = []
    if filename_only:
        warnings.append(
            f"cockpit layer from filename only ('{stem}'): no cockpit "
            "content found in the file")
    if parsed.is_cockpit and parsed.cockpit_sources == ["GLOBAL_cockpit_lit"]:
        warnings.append("cockpit layer from GLOBAL_cockpit_lit only")
    if not rig and parsed.keyframe_blocks:
        warnings.append(
            f"ANIM blocks present but none animated "
            f"({parsed.keyframe_blocks} static block(s) folded); "
            "imported static")
    if rig and any("gear" in (node.dataref or "").lower() for node in keyed):
        warnings.append(
            "gear animation at frame 0 is the native (dataref 0) pose, "
            "not the parked pose")
    if parsed.loop_lines_unattached:
        warnings.append(
            f"{parsed.loop_lines_unattached} ANIM_keyframe_loop line(s) "
            "could not be attached to any animation block and were ignored")

    return DetectionResult(
        rig=rig,
        cockpit=cockpit,
        pose="native" if rig else "parked",
        signals=signals,
        warnings=warnings,
        keyed_nodes=len(keyed),
        visibility_nodes=len(vis_nodes),
        visibility_rules=vis_rules,
        lights=n_lights,
        manipulators=n_manips,
        light_levels=n_levels,
        emitters=n_emitters,
    )


__all__ = [
    "XPlaneObjError",
    "MaterialSpec",
    "LODInfo",
    "AnimNode",
    "VisibilityRule",
    "Manipulator",
    "LightRecord",
    "LightLevel",
    "ParsedObj",
    "parse_xplane_obj",
    "normalize_texture_path",
    "IDENTITY",
    "mat_mul",
    "mat_translation",
    "mat_rotation",
    "mat_to_blender",
    "xp_to_blender_vec",
    "_keys_value_at",
    "_keys_are_animated",
    "_range_value_at",
    "_gear_ground_dataref_value",
    # 0.8.0: .acf parsing, placement and automatic identification.
    "AcfSlot",
    "AcfLight",
    "ParsedAcf",
    "parse_acf",
    "acf_offset_matrix",
    "Emitter",
    "DetectionResult",
    "hidden_triangle_warning",
    "_detect_import_settings",
    "ACF_FLAG_PREFILL",
    "ACF_FLAG_WRECKAGE",
    "ACF_FLAG_COCKPIT_INN",
    "ACF_FLAG_COCKPIT_OUT",
    "ACF_COCKPIT_BITS",
    "ACF_IGNORED_SECTIONS",
]
