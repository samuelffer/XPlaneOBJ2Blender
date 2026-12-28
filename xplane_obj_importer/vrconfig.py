"""X-Plane aircraft VR configuration (``<acf>_vrconfig.txt``) — pure Python.

0.13.0: the ``.acf`` operator reads the aircraft's ``_vrconfig.txt``
instead of listing it as ignored.  Preservation = read + store +
report only: no write-back, no editing UI, no XP2B changes.

Format: Laminar, "Aircraft VR Configuration (_vrconfig.txt) File
Format Specification" (developer.x-plane.com, last updated
2024-01-18).  This module is the *reader* only, and follows the
``parser.py`` precedent (pure functions, dataclasses, no ``bpy``):

* every line is kept with its index, and re-emitting the stored lines
  reproduces the file byte for byte (line ending and trailing-newline
  state included; a BOM is stripped on read, UTF-8 with latin-1
  fallback — the same rule as ``parse_acf``);
* numbers are read leniently — the C90B GTN ship file writes
  ``PRESET_XYZ -0.3658, 0.8704, -0.5053`` with commas, and X-Plane
  accepts it; ``PRESET_PSI`` is documented 0-360 but the corpus
  contains ``-3.0`` — values are kept as written, never normalised;
* a directive whose numbers cannot be read at all (the H145 file's
  ``-2.8.`` AABB typo) makes that one directive unparsed — the block
  and the file still import, with a warning and the raw line kept.

Three facts from the spec that the code has to carry, because getting
any of them wrong is silent — the aircraft loads, the hotspots are
just in the wrong place:

1. **Two coordinate frames.** ``AABB`` and ``PRESET_XYZ`` are in
   *aircraft* coordinates: metres, +X right, +Y up, +Z aft.
   ``YOKE_MANIP_*`` and ``JOYSTICK_MANIP`` are in **OBJ units**
   instead (the object's own frame).  The yoke/joystick lines are
   therefore stored raw, never parsed into typed fields.
2. **Three origins**, chosen by ``REF_POINT_ACF``: absent means the
   origin is the aircraft's *current* CG (from the ``.acf``);
   bare means the Plane Maker authoring point; with ``Y Z`` it means
   the *old* CG, as a (Y, Z) offset in metres from the authoring
   point.  :func:`VrConfig.origin` resolves the three forms.
3. **``BEGIN_MANIP`` is keyed by the OBJ manipulator**, not by
   ``ACTION``: a block may retype a ``command_switch_up_down`` into a
   ``command_axis`` for VR, and the key stays the OBJ's own type.
   The key is (type, a, b) — the type plus one or two
   commands/datarefs — plus the optional tooltip, which only
   disambiguates two otherwise identical manipulators.
"""

import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

SUFFIX = "_vrconfig.txt"
HEADER = ("A", "1100", "VRCONFIG")

#: hotspot kinds: a SITTING hotspot places the *head* at PRESET_XYZ,
#: a STANDING one places the *feet* there (so a preview camera needs
#: an eye height).
KINDS = ("SITTING", "STANDING")

#: flags a manip block can carry: no argument, so presence is the value.
FLAGS = ("HOLD_MANIP", "INVERT_MANIP", "WRAP_MANIP", "DISABLE_VISUALS")

#: directives with numbers, and how many each takes (SWITCH_THRESHOLD
#: is degrees then metres off-axis — the spec's own wording).
VALUED = {"DEG_PER_ACTION": 1, "SWITCH_THRESHOLD": 2}

#: default eye height above the floor for a STANDING hotspot, metres.
#: Preview only — the file always stores the feet position.
EYE_HEIGHT = 1.70

_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _numbers(tokens):
    """Floats from a token list, tolerating ``-0.36,`` and stray text.

    A token that is not a number is skipped, not an error — the
    caller checks the arity and drops the directive (with a warning)
    when too few numbers survive.
    """
    out = []
    for tok in tokens:
        tok = tok.replace(",", "")
        if _NUM.match(tok):
            out.append(float(tok))
    return out


@dataclass
class Hotspot:
    """One ``BEGIN_TELEPORT_HOTSPOT`` block."""

    kind: str = "SITTING"
    name: str = ""
    aabb: Optional[Tuple[float, ...]] = None  # 6 aircraft metres, or None
    xyz: Optional[Tuple[float, ...]] = None   # 3 aircraft metres, or None
    psi: float = 0.0    # heading, degrees about +Y
    the: float = 0.0    # pitch, degrees about +X
    phi: float = 0.0    # roll, degrees about +Z
    lines: List[str] = field(default_factory=list)  # raw, BEGIN..END
    first_line: int = 0  # 0-based index into VrConfig.lines

    @property
    def centre(self):
        """AABB centre, aircraft metres."""
        x1, y1, z1, x2, y2, z2 = self.aabb
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, (z1 + z2) / 2.0)

    @property
    def size(self):
        """AABB extents, metres (always positive — a file may write min>max)."""
        x1, y1, z1, x2, y2, z2 = self.aabb
        return (abs(x2 - x1), abs(y2 - y1), abs(z2 - z1))

    def eye(self):
        """Where a preview camera goes: the stored point, raised for STANDING."""
        x, y, z = self.xyz
        return (x, y + (EYE_HEIGHT if self.kind == "STANDING" else 0.0), z)


@dataclass
class Manip:
    """One ``BEGIN_MANIP`` block: a VR override of an OBJ manipulator."""

    type: str = ""       # the OBJ's type, without `ATTR_manip_`
    a: Optional[str] = None  # command / dataref 1
    b: Optional[str] = None  # command / dataref 2, or None
    tooltip: Optional[str] = None  # disambiguator, rarely used
    action: str = ""     # raw ACTION line, if the block retypes it
    deg_per_action: Optional[float] = None
    switch_threshold: Optional[Tuple[float, float]] = None
    flags: List[str] = field(default_factory=list)
    yoke: Optional[str] = None       # raw YOKE_MANIP_* line, never parsed
    joystick: Optional[str] = None   # raw JOYSTICK_MANIP line, never parsed
    options: List[str] = field(default_factory=list)  # raw directive lines
    lines: List[str] = field(default_factory=list)    # raw, BEGIN..END
    first_line: int = 0  # 0-based index into VrConfig.lines
    sources: List[str] = field(default_factory=list)  # resolved, by resolve()

    def key(self):
        """Lookup key against the OBJ side: (type, a, b-or-None)."""
        return (self.type, self.a, self.b)


@dataclass
class VrConfig:
    """A parsed ``<acf>_vrconfig.txt``."""

    path: str = ""
    lines: List[str] = field(default_factory=list)  # whole file, endings stripped
    ending: str = "\n"        # "\n", "\r\n" or "\r"
    trailing: bool = True     # whether the file ends with a newline
    header: List[str] = field(default_factory=list)  # the 3 header lines
    ref_point_raw: Optional[str] = None  # the REF_POINT_ACF line, if any
    ref_point: Optional[Tuple[float, float]] = None  # (y, z) m, or None bare
    hotspots: List[Hotspot] = field(default_factory=list)
    manips: List[Manip] = field(default_factory=list)
    unknown: List[Tuple[int, str]] = field(default_factory=list)  # (1-based line, text)
    warnings: List[str] = field(default_factory=list)

    @property
    def header_valid(self) -> bool:
        """The three header lines are exactly A / 1100 / VRCONFIG."""
        return list(self.header) == list(HEADER)

    def text(self) -> str:
        """Re-emit the file exactly as it was read.

        Byte for byte: the line ending is the file's own, and a file
        that does not end with a newline does not gain one.  (A BOM
        stripped on read is not re-emitted.)
        """
        body = self.ending.join(self.lines)
        return body + self.ending if self.trailing else body

    def ref_point_offset(self):
        """``REF_POINT_ACF`` as (y, z) metres, ``None`` for no line, (0, 0) bare."""
        if self.ref_point_raw is None:
            return None
        return self.ref_point or (0.0, 0.0)

    def origin_kind(self) -> str:
        """Which origin rule applies: ``cg`` | ``acf`` | ``acf_old_cg``."""
        if self.ref_point_raw is None:
            return "cg"
        return "acf" if not self.ref_point else "acf_old_cg"

    def origin(self, cg_feet=None):
        """Where aircraft coordinates start, in the authoring-point frame (m).

        ``cg_feet`` is the aircraft's own CG from the ``.acf``
        (``ParsedAcf.cg``, feet).  It is only needed for the common
        case where the file has no ``REF_POINT_ACF``; X-Plane then
        measures from the CG.

        Returns ``{"kind", "offset", "note"}`` — the offset is metres
        in the authoring-point frame (X right, Y up, Z aft), which is
        the frame the ``.acf``'s own ``_obja/<n>/_v10_att_*_acf_prt_ref``
        offsets live in.
        """
        kind = self.origin_kind()
        if kind == "cg":
            if cg_feet is None:
                return {"kind": kind, "offset": (0.0, 0.0, 0.0),
                        "note": "no CG in .acf - coordinates used as they are"}
            x, y, z = (v * 0.3048 for v in cg_feet)
            return {"kind": kind, "offset": (x, y, z),
                    "note": "origin is the aircraft CG (%.2f, %.2f, %.2f m)"
                            % (x, y, z)}
        y, z = self.ref_point_offset()
        return {"kind": kind, "offset": (0.0, y, z),
                "note": "origin is REF_POINT_ACF (%.3f, %.3f m)" % (y, z)}

    def hotspot_xyz(self, hotspot, origin):
        """Aircraft-frame eye position of a hotspot in metres, origin applied."""
        ox, oy, oz = origin["offset"]
        x, y, z = hotspot.eye()
        return (x + ox, y + oy, z + oz)


def manip_key(raw: str):
    """Lookup key for an ``ATTR_manip_*`` OBJ line.

    ``ATTR_manip_command_knob  hand  cmd1  cmd2  tooltip`` and
    ``ATTR_manip_axis_knob  hand  0.0 1.0 0.05 0.25  dref  tooltip``
    put a cursor word and (for axis types) numeric ranges between the
    type and the commands/datarefs, so the key is the type plus the
    commands/datarefs that follow.  Those are the tokens with a ``/``
    in them (every command and dataref in X-Plane is ``sim/...``,
    ``laminar/...`` or ``custom/...``); the free-text tooltip is not
    one.  Tooltips are dropped from the key: X-Plane matches on the
    type and the commands/datarefs and only falls back to the tooltip
    when two manipulators are otherwise identical.
    """
    words = raw.split()
    if not words:
        return None
    head = words[0]
    if not head.startswith("ATTR_manip_"):
        return None
    kind = head[len("ATTR_manip_"):]
    body = words[2:] if len(words) > 1 else []  # [1] is the cursor word
    args = [w for w in body
            if "/" in w and not _NUM.match(w.replace(",", ""))]
    return (kind, args[0] if args else None,
            args[1] if len(args) > 1 else None)


def manip_key_for_record(manip) -> Optional[Tuple[str, Optional[str], Optional[str]]]:
    """Lookup key for a parsed :class:`parser.Manipulator` record.

    The record's own ``ATTR_manip_*`` line is the last of its
    ``raw_lines``; when it is missing (a record built without one),
    the key is rebuilt from the type plus the ``/``-bearing parameter
    tokens.
    """
    for raw in reversed(getattr(manip, "raw_lines", []) or []):
        key = manip_key(raw)
        if key is not None:
            return key
    args = [t for t in getattr(manip, "params", ())
            if isinstance(t, str) and "/" in t]
    return (getattr(manip, "type", ""),
            args[0] if args else None,
            args[1] if len(args) > 1 else None)


def manip_index(pairs):
    """``{key: [(source, manip), ...]}`` from ``(source, Manipulator)`` pairs.

    ``source`` is whatever the caller resolves to (the per-OBJ root
    object in the Blender build).  A manipulator with one
    command/dataref is addressed without a second argument in the
    vrconfig, so the short key is indexed too.
    """
    index: Dict[Tuple, list] = {}
    for source, manip in pairs:
        key = manip_key_for_record(manip)
        if key is None:
            continue
        index.setdefault(key, []).append((source, manip))
        index.setdefault((key[0], key[1], None), []).append((source, manip))
    return index


def _raw_line_of(manip) -> str:
    """The manipulator's own ``ATTR_manip_*`` line, or ``""``."""
    for raw in reversed(getattr(manip, "raw_lines", []) or []):
        if raw.split(None, 1) and raw.split()[0].startswith("ATTR_manip_"):
            return raw
    return ""


def resolve(vr: VrConfig, index):
    """Attach the OBJ side to every manip block; returns the unresolved ones.

    ``index`` comes from :func:`manip_index`.  Each block records its
    resolved ``sources`` (the caller's source labels — per-OBJ root
    object names in the Blender build); an empty list means the
    vrconfig points at a manipulator this aircraft no longer has,
    which is a real condition in the wild (Laminar's CitationX ships
    three of them) and the one thing worth warning about at import
    time.  When several candidates match, the tooltip disambiguates
    when it names exactly one of them; otherwise the first match (in
    import order) wins and the ambiguity is recorded in
    ``vr.warnings`` — never silently tag both.
    """
    missing = []
    for m in vr.manips:
        hits = index.get(m.key()) or index.get((m.type, m.a, None)) or []
        seen = []
        for source, _manip in hits:
            if source not in seen:
                seen.append(source)
        if len(seen) > 1 and m.tooltip:
            narrowed = [s for (s, manip) in hits
                        if m.tooltip in _raw_line_of(manip)]
            narrowed = [s for s in dict.fromkeys(narrowed)]
            if narrowed:
                seen = narrowed
        if len(seen) > 1:
            vr.warnings.append(
                f"manip '{m.type} {m.a or ''} {m.b or ''}' matches "
                f"{len(seen)} manipulators; resolved to the first "
                f"({seen[0]})")
            seen = seen[:1]
        m.sources = seen
        if not seen:
            missing.append(m)
    return missing


def view_vectors(psi, the, phi):
    """Camera basis for a hotspot orientation, in X-Plane aircraft axes.

    ``PSI`` is a heading about +Y (0 = forward, 90 = toward the right
    wing), ``THE`` a pitch about +X (90 = straight up), ``PHI`` a roll
    about +Z (90 = right ear to the shoulder).  Returns ``(forward,
    up)`` as unit vectors; both are rotated by PHI, so a preview
    camera built from them is upright at PHI = 0 and leans correctly
    otherwise.  ``PRESET_PSI`` is kept as written (never normalised).
    """
    p, t = math.radians(psi), math.radians(the)
    forward = (math.sin(p) * math.cos(t), math.sin(t),
               -math.cos(p) * math.cos(t))
    up = _rotate((0.0, 1.0, 0.0), forward, math.radians(phi))
    return forward, up


def _rotate(vec, axis, angle):
    """Rodrigues rotation of `vec` about the unit `axis`."""
    if abs(angle) < 1e-12:
        return vec
    kx, ky, kz = axis
    vx, vy, vz = vec
    c, s = math.cos(angle), math.sin(angle)
    dot = kx * vx + ky * vy + kz * vz
    cross = (ky * vz - kz * vy, kz * vx - kx * vz, kx * vy - ky * vx)
    return (vx * c + cross[0] * s + kx * dot * (1 - c),
            vy * c + cross[1] * s + ky * dot * (1 - c),
            vz * c + cross[2] * s + kz * dot * (1 - c))


def to_bl(vec):
    """X-Plane (x, y, z) -> Blender (x, -z, y); works for points and vectors."""
    return (vec[0], -vec[2], vec[1])


def parse_text(text, path="") -> VrConfig:
    """Parse a vrconfig file that is already in memory."""
    vr = VrConfig()
    vr.path = path
    if text.startswith("\ufeff"):
        text = text[1:]  # BOM stripped on read, like parse_acf's utf-8-sig
    if "\r\n" in text:
        vr.ending = "\r\n"
    elif "\r" in text:
        vr.ending = "\r"
    body = text.replace("\r\n", "\n").replace("\r", "\n")
    vr.trailing = body.endswith("\n") or body == ""
    vr.lines = body.split("\n")
    if vr.lines and vr.lines[-1] == "":
        vr.lines.pop()  # the trailing newline, not a line

    cur_hotspot = None
    cur_manip = None
    seen_header = 0
    for i, line in enumerate(vr.lines):
        stripped = line.strip()
        if not stripped or stripped[0] in "#;":
            continue
        words = stripped.split()
        word = words[0]
        if seen_header < 3:
            # The header is the first three content lines, verbatim.
            vr.header.append(stripped)
            seen_header += 1
            continue
        if cur_hotspot is not None:
            cur_hotspot.lines.append(line)
            if word == "END_TELEPORT_HOTSPOT":
                vr.hotspots.append(cur_hotspot)
                cur_hotspot = None
            elif word == "AABB":
                nums = _numbers(words[1:])
                if len(nums) >= 6:
                    cur_hotspot.aabb = tuple(nums[:6])
                else:
                    vr.warnings.append(
                        f"line {i + 1}: AABB '{stripped}' has "
                        f"{len(nums)} readable number(s), expected 6; "
                        "hotspot imported without a grab volume")
            elif word == "PRESET_XYZ":
                nums = _numbers(words[1:])
                if len(nums) >= 3:
                    cur_hotspot.xyz = tuple(nums[:3])
                else:
                    vr.warnings.append(
                        f"line {i + 1}: PRESET_XYZ '{stripped}' has "
                        f"{len(nums)} readable number(s), expected 3; "
                        "hotspot imported without a position")
            elif word == "PRESET_PSI":
                nums = _numbers(words[1:])
                if nums:
                    cur_hotspot.psi = nums[0]
                else:
                    vr.warnings.append(
                        f"line {i + 1}: PRESET_PSI '{stripped}' has no "
                        "readable number; kept at 0")
            elif word == "PRESET_THE":
                nums = _numbers(words[1:])
                if nums:
                    cur_hotspot.the = nums[0]
                else:
                    vr.warnings.append(
                        f"line {i + 1}: PRESET_THE '{stripped}' has no "
                        "readable number; kept at 0")
            elif word == "PRESET_PHI":
                nums = _numbers(words[1:])
                if nums:
                    cur_hotspot.phi = nums[0]
                else:
                    vr.warnings.append(
                        f"line {i + 1}: PRESET_PHI '{stripped}' has no "
                        "readable number; kept at 0")
            else:
                vr.unknown.append((i + 1, stripped))
            continue
        if cur_manip is not None:
            cur_manip.lines.append(line)
            if word == "END_MANIP":
                vr.manips.append(cur_manip)
                cur_manip = None
            elif word == "ACTION":
                cur_manip.action = stripped
                cur_manip.options.append(stripped)
            elif word in VALUED:
                cur_manip.options.append(stripped)
                nums = _numbers(words[1:])
                if word == "DEG_PER_ACTION":
                    if nums:
                        cur_manip.deg_per_action = nums[0]
                    else:
                        vr.warnings.append(
                            f"line {i + 1}: DEG_PER_ACTION '{stripped}' "
                            "has no readable number; kept unset")
                else:  # SWITCH_THRESHOLD
                    if len(nums) >= 2:
                        cur_manip.switch_threshold = (nums[0], nums[1])
                    else:
                        vr.warnings.append(
                            f"line {i + 1}: SWITCH_THRESHOLD '{stripped}' "
                            f"has {len(nums)} readable number(s), expected "
                            "2; kept unset")
            elif word in FLAGS:
                cur_manip.flags.append(word)
                cur_manip.options.append(stripped)
            elif word in ("YOKE_MANIP_ROTATE", "YOKE_MANIP_TRANSLATE"):
                # Stored raw (DESIGN-vrconfig §7.1): the token layout of
                # the yoke lines is prose-described only, so the numbers
                # are not parsed into typed fields.
                cur_manip.yoke = stripped
                cur_manip.options.append(stripped)
            elif word == "JOYSTICK_MANIP":
                cur_manip.joystick = stripped
                cur_manip.options.append(stripped)
            else:
                vr.unknown.append((i + 1, stripped))
                cur_manip.options.append(stripped)
            continue
        if word == "BEGIN_TELEPORT_HOTSPOT":
            hs = Hotspot()
            hs.first_line = i
            hs.lines = [line]
            args = words[1:]
            if args and args[0].upper() in KINDS:
                hs.kind = args[0].upper()
                args = args[1:]
            hs.name = " ".join(args)
            cur_hotspot = hs
        elif word == "BEGIN_MANIP":
            mb = Manip()
            mb.first_line = i
            mb.lines = [line]
            args = words[1:]
            if args:
                mb.type = args[0]
            if len(args) > 1:
                mb.a = args[1]
            if len(args) > 2:
                mb.b = args[2]
            if len(args) > 3:  # the optional tooltip
                mb.tooltip = " ".join(args[3:])
            cur_manip = mb
        elif word == "REF_POINT_ACF":
            vr.ref_point_raw = stripped
            nums = _numbers(words[1:])
            if len(nums) == 0:
                vr.ref_point = None  # bare: the authoring point
            elif len(nums) == 2:
                vr.ref_point = (nums[0], nums[1])
            else:
                vr.ref_point = (nums[0], nums[1]) if len(nums) > 2 else None
                vr.warnings.append(
                    f"line {i + 1}: REF_POINT_ACF takes 0 or 2 numbers, "
                    f"got {len(nums)}; using the first two")
        elif word in ("END_TELEPORT_HOTSPOT", "END_MANIP"):
            vr.unknown.append((i + 1, stripped))  # unbalanced terminator
            vr.warnings.append(
                f"line {i + 1}: unbalanced {word} with no open block")
        else:
            vr.unknown.append((i + 1, stripped))
    if cur_hotspot is not None:
        vr.hotspots.append(cur_hotspot)  # unterminated: keep what we have
        vr.warnings.append(
            f"line {cur_hotspot.first_line + 1}: BEGIN_TELEPORT_HOTSPOT "
            f"'{cur_hotspot.name}' has no END_TELEPORT_HOTSPOT; "
            "kept as parsed")
    if cur_manip is not None:
        vr.manips.append(cur_manip)
        vr.warnings.append(
            f"line {cur_manip.first_line + 1}: BEGIN_MANIP "
            f"'{cur_manip.type}' has no END_MANIP; kept as parsed")
    return vr


def parse(path: str) -> VrConfig:
    """Parse a ``<acf>_vrconfig.txt`` file (BOM stripped, UTF-8/latin-1)."""
    with open(path, "rb") as handle:
        raw = handle.read()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return parse_text(text, path)


def find(acf_path: str):
    """The vrconfig that belongs to an .acf, or None.

    The name has to match the ACF's prefix and sit in the same folder
    — that is how X-Plane finds it, so the same rule is used here.
    """
    if not acf_path:
        return None
    stem = os.path.splitext(os.path.basename(acf_path))[0]
    candidate = os.path.join(os.path.dirname(acf_path), stem + SUFFIX)
    return candidate if os.path.isfile(candidate) else None


def find_for_obj(obj_path: str):
    """The vrconfig that belongs to a single OBJ, or None (0.14.0).

    A lone OBJ has no .acf to name the file after, so the search is
    by folder, nearest first: the OBJ's own directory, then its
    parent, then its grandparent.  In each directory the first
    ``*_vrconfig.txt`` wins — preferring one whose stem matches the
    OBJ's stem (``cockpit_vrconfig.txt`` for ``cockpit.obj``), then
    alphabetical order, so a folder with several aircraft stays
    deterministic.  This is a lookup for the single-OBJ import
    option only; X-Plane itself reads the vrconfig next to the .acf.
    """
    if not obj_path:
        return None
    obj_dir = os.path.dirname(os.path.abspath(obj_path))
    obj_stem = os.path.splitext(os.path.basename(obj_path))[0]
    folder = obj_dir
    for _ in range(3):
        try:
            names = sorted(n for n in os.listdir(folder)
                           if n.endswith(SUFFIX))
        except OSError:
            names = []
        if names:
            same_stem = obj_stem + SUFFIX
            if same_stem in names:
                return os.path.join(folder, same_stem)
            return os.path.join(folder, names[0])
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    return None
