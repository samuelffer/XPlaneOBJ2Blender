"""Pure-Python unit tests for the _vrconfig.txt reader (0.13.0, no Blender).

Run with:  python -m unittest discover -s tests -p "test_vrconfig.py" -v

Covers DESIGN-vrconfig.md §9.1 T-syn-1..T-syn-6 (synthetic fixtures) and
§9.2 T-real-1/T-real-2/T-real-5 (the real staged files, skipped when the
staging is absent).  The Blender-side build (cameras, boxes, collections,
report lines) is covered by tests/test_vrconfig_blender.py.
"""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from xplane_obj_importer import vrconfig  # noqa: E402
from xplane_obj_importer.parser import parse_acf  # noqa: E402
from xplane_obj_importer.parser import Manipulator  # noqa: E402

AIRCRAFT_DIR = os.path.join(ROOT, "..", "aircraft")
H145_VR = os.path.join(AIRCRAFT_DIR, "h145", "H145_vrconfig.txt")
H145_ACF = os.path.join(AIRCRAFT_DIR, "h145", "H145.acf")
LU737_VR = os.path.join(AIRCRAFT_DIR, "lu737", "737_80NG_vrconfig.txt")
LU737_ACF = os.path.join(AIRCRAFT_DIR, "lu737", "737_80NG.acf")
LU737_VARIANTS = ["737_9ENG", "737_60NG", "737_70NG", "737_90NG"]


def _synthetic(body: str) -> vrconfig.VrConfig:
    return vrconfig.parse_text("A\n1100\nVRCONFIG\n\n" + body)


class TestVrconfigSynthetic(unittest.TestCase):
    def test_header_only(self):
        # T-syn-1: an empty-but-valid file (an XP11 workaround) parses.
        vr = vrconfig.parse_text("A\n1100\nVRCONFIG\n")
        self.assertTrue(vr.header_valid)
        self.assertEqual(vr.hotspots, [])
        self.assertEqual(vr.manips, [])
        self.assertEqual(vr.warnings, [])

    def test_sitting_and_standing_comma_numbers_psi_kept(self):
        # T-syn-2: comma tolerance, PSI kept as written, STANDING eye.
        vr = _synthetic(
            "BEGIN_TELEPORT_HOTSPOT SITTING Pilot's Seat\n"
            "   AABB -0.6843 0.2635 -0.9620 -0.0843 0.4635 -0.3620\n"
            "   PRESET_XYZ -0.3843, 0.9135, -0.6620\n"
            "   PRESET_PSI -3.0\n"
            "   PRESET_THE 0.0000\n"
            "   PRESET_PHI 0.0000\n"
            "END_TELEPORT_HOTSPOT\n"
            "\n"
            "BEGIN_TELEPORT_HOTSPOT STANDING Observer\n"
            "   AABB 0.1000 0.2000 -0.3000 0.5000 0.6000 0.1000\n"
            "   PRESET_XYZ 0.3000 0.4000 -0.1000\n"
            "   PRESET_PSI 180.0\n"
            "   PRESET_THE -10.0\n"
            "   PRESET_PHI 5.0\n"
            "END_TELEPORT_HOTSPOT\n")
        self.assertEqual(len(vr.hotspots), 2)
        sitting, standing = vr.hotspots
        self.assertEqual(sitting.kind, "SITTING")
        self.assertEqual(sitting.name, "Pilot's Seat")
        # Commas tolerated; PSI -3.0 kept as written, never normalised.
        self.assertEqual(sitting.xyz, (-0.3843, 0.9135, -0.6620))
        self.assertEqual(sitting.psi, -3.0)
        self.assertEqual(sitting.aabb,
                         (-0.6843, 0.2635, -0.9620, -0.0843, 0.4635, -0.3620))
        self.assertEqual(sitting.eye(), (-0.3843, 0.9135, -0.6620))
        self.assertEqual(standing.kind, "STANDING")
        # STANDING eye = feet + 1.70 m (preview-only convention).
        self.assertEqual(standing.eye(), (0.3, 0.4 + 1.70, -0.1))
        self.assertEqual(standing.angles if hasattr(standing, "angles") else
                         (standing.psi, standing.the, standing.phi),
                         (180.0, -10.0, 5.0))

    def test_origin_three_forms(self):
        # T-syn-3: REF_POINT_ACF bare / Y Z / absent, CG (0, 0, 12 ft).
        cg = (0.0, 0.0, 12.0)
        absent = _synthetic("")
        self.assertEqual(absent.origin_kind(), "cg")
        self.assertEqual(absent.origin(cg)["offset"],
                         (0.0, 0.0, 12.0 * 0.3048))
        bare = _synthetic("REF_POINT_ACF\n")
        self.assertEqual(bare.origin_kind(), "acf")
        self.assertEqual(bare.origin(cg)["offset"], (0.0, 0.0, 0.0))
        old = _synthetic("REF_POINT_ACF 0.3048 10.2108\n")
        self.assertEqual(old.origin_kind(), "acf_old_cg")
        self.assertEqual(old.origin(cg)["offset"], (0.0, 0.3048, 10.2108))
        # No CG at all: coordinates used as they are.
        self.assertEqual(absent.origin(None)["offset"], (0.0, 0.0, 0.0))

    def test_manip_keys_action_retype(self):
        # T-syn-4: keys are (type, a, b); ACTION kept raw; key stays OBJ type.
        vr = _synthetic(
            "BEGIN_MANIP axis_knob laminar/c90/airCon/dial/cabin_temp\n"
            "\tDEG_PER_ACTION 2\n"
            "END_MANIP\n"
            "\n"
            "BEGIN_MANIP command_switch_up_down sim/autopilot/speed_knob_push "
            "sim/autopilot/speed_knob_pull Autopilot Speed Knob\n"
            "\tACTION command_axis 0.0 0.0 0.2 sim/autopilot/speed_knob_push "
            "sim/autopilot/speed_knob_pull\n"
            "\tHOLD_MANIP\n"
            "END_MANIP\n"
            "\n"
            "BEGIN_MANIP drag_xy sim/cockpit2/controls/yoke_roll_ratio "
            "sim/cockpit2/controls/yoke_pitch_ratio\n"
            "\tYOKE_MANIP_ROTATE -0.5075 -0.4866 2.1775 -1 0.0 0.0 10.0 -10.0 "
            "-0.5075 0.3174 2.1764 -0.0000 -0.0872 -0.9962 -107.5 107.5\n"
            "END_MANIP\n")
        self.assertEqual(len(vr.manips), 3)
        one, two, yoke = vr.manips
        self.assertEqual(one.key(), ("axis_knob",
                                     "laminar/c90/airCon/dial/cabin_temp", None))
        self.assertEqual(one.deg_per_action, 2)
        self.assertEqual(two.key(), ("command_switch_up_down",
                                     "sim/autopilot/speed_knob_push",
                                     "sim/autopilot/speed_knob_pull"))
        self.assertEqual(two.tooltip, "Autopilot Speed Knob")
        # The ACTION retypes the manipulator for VR; the key stays the OBJ type.
        self.assertTrue(two.action.startswith("ACTION command_axis"))
        self.assertIn("HOLD_MANIP", two.flags)
        self.assertEqual(yoke.key(), ("drag_xy",
                                      "sim/cockpit2/controls/yoke_roll_ratio",
                                      "sim/cockpit2/controls/yoke_pitch_ratio"))
        self.assertTrue(yoke.yoke.startswith("YOKE_MANIP_ROTATE"))

    def test_flags_valued_yoke_joystick(self):
        # T-syn-5: all four flags + valued directives + raw yoke/joystick.
        vr = _synthetic(
            "BEGIN_MANIP command_knob sim/test/knob_up sim/test/knob_dn\n"
            "\tDEG_PER_ACTION 30\n"
            "\tSWITCH_THRESHOLD 15 0.05\n"
            "\tHOLD_MANIP\n"
            "\tWRAP_MANIP\n"
            "\tINVERT_MANIP\n"
            "\tDISABLE_VISUALS\n"
            "\tYOKE_MANIP_ROTATE 0 0 0 -1 0 0 10 -10 0 0 0 0 0 -1 -30 30\n"
            "\tJOYSTICK_MANIP 1 2 3\n"
            "END_MANIP\n")
        (manip,) = vr.manips
        self.assertEqual(manip.deg_per_action, 30)
        self.assertEqual(manip.switch_threshold, (15.0, 0.05))
        self.assertEqual(sorted(manip.flags),
                         ["DISABLE_VISUALS", "HOLD_MANIP", "INVERT_MANIP",
                          "WRAP_MANIP"])
        # YOKE/JOYSTICK lines are stored raw, never parsed into fields.
        self.assertTrue(manip.yoke.startswith("YOKE_MANIP_ROTATE"))
        self.assertEqual(manip.joystick, "JOYSTICK_MANIP 1 2 3")

    def test_malformed_file_survives(self):
        # T-syn-6: malformed numbers, unterminated block, unknown
        # directive, unbalanced END_MANIP, commented-out block, CRLF +
        # no trailing newline, BOM.
        text = ("\ufeffA\r\n1100\r\nVRCONFIG\r\n\r\n"
                "BEGIN_TELEPORT_HOTSPOT SITTING Typo Seat\r\n"
                "\tAABB -0.59 -0.28 -2.8. -0.19 0.47 -2.4\r\n"
                "\tPRESET_XYZ -0.39 0.47 -2.5\r\n"
                "\tPRESET_PSI 0.0\r\n"
                "\tBOGUS_DIRECTIVE 1 2 3\r\n"
                "END_TELEPORT_HOTSPOT\r\n"
                "END_MANIP\r\n"
                "#BEGIN_MANIP command_knob sim/a sim/b\r\n"
                "#\tDEG_PER_ACTION 5\r\n"
                "#END_MANIP\r\n"
                "BEGIN_MANIP command_knob sim/c sim/d\r\n"
                "\tDEG_PER_ACTION 5")
        vr = vrconfig.parse_text(text)
        self.assertTrue(vr.header_valid)
        self.assertEqual(len(vr.hotspots), 1)
        # The -2.8. AABB is dropped with a warning; the hotspot survives.
        self.assertIsNone(vr.hotspots[0].aabb)
        self.assertEqual(vr.hotspots[0].xyz, (-0.39, 0.47, -2.5))
        # Unknown directive recorded; unbalanced END_MANIP recorded.
        self.assertEqual(len(vr.unknown), 2)
        self.assertTrue(any("BOGUS_DIRECTIVE" in t for _, t in vr.unknown))
        # Commented-out block skipped entirely.
        self.assertEqual(len(vr.manips), 1)
        # Unterminated block kept, with a warning.
        self.assertEqual(vr.manips[0].type, "command_knob")
        self.assertTrue(any("no END_MANIP" in w for w in vr.warnings))
        # CRLF preserved; no trailing newline; stored text byte-identical.
        self.assertEqual(vr.ending, "\r\n")
        self.assertFalse(vr.trailing)
        self.assertEqual(vr.text(), text.lstrip("\ufeff"))

    def test_find(self):
        import tempfile
        tmp = tempfile.mkdtemp(prefix="xp_vr_find_")
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        acf_path = os.path.join(tmp, "Cessna_172SP.acf")
        vr_path = os.path.join(tmp, "Cessna_172SP_vrconfig.txt")
        open(acf_path, "w").close()
        self.assertIsNone(vrconfig.find(acf_path))
        open(vr_path, "w").close()
        self.assertEqual(vrconfig.find(acf_path), vr_path)
        self.assertIsNone(vrconfig.find(""))

    def test_manip_key_and_resolve(self):
        # Keying skips the cursor word and axis numeric ranges; the
        # short (type, a, None) key resolves one-arg blocks.
        raw = ("ATTR_manip_axis_knob hand 0.0 1.0 0.05 0.25 "
               "sim/test/dref Knob Tooltip")
        self.assertEqual(vrconfig.manip_key(raw),
                         ("axis_knob", "sim/test/dref", None))
        raw2 = "ATTR_manip_command_knob hand sim/a sim/b Tooltip words"
        self.assertEqual(vrconfig.manip_key(raw2),
                         ("command_knob", "sim/a", "sim/b"))
        records = [
            Manipulator(type="axis_knob", params=(0.0, 1.0, "sim/test/dref"),
                        raw_lines=[raw]),
            Manipulator(type="command_knob", params=("sim/a", "sim/b"),
                        raw_lines=[raw2]),
        ]
        index = vrconfig.manip_index([("cockpit.obj", r) for r in records])
        vr = _synthetic(
            "BEGIN_MANIP axis_knob sim/test/dref\n"
            "\tDEG_PER_ACTION 2\n"
            "END_MANIP\n"
            "BEGIN_MANIP command_knob sim/a sim/b\n"
            "\tDEG_PER_ACTION 2\n"
            "END_MANIP\n"
            "BEGIN_MANIP command_knob sim/gone sim/gone2\n"
            "\tDEG_PER_ACTION 2\n"
            "END_MANIP\n")
        missing = vrconfig.resolve(vr, index)
        self.assertEqual(vr.manips[0].sources, ["cockpit.obj"])
        self.assertEqual(vr.manips[1].sources, ["cockpit.obj"])
        self.assertEqual(vr.manips[2].sources, [])
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0].type, "command_knob")

    def test_resolve_ambiguity_first_match_and_warning(self):
        # Two identical drag_xy manipulators (the yoke case: pilot and
        # co-pilot act on the same datarefs).  Without a tooltip the
        # first match wins, with a warning; the tooltip disambiguates.
        records = [
            Manipulator(type="drag_xy",
                        params=("sim/cockpit2/controls/yoke_roll_ratio",
                                "sim/cockpit2/controls/yoke_pitch_ratio"),
                        raw_lines=["ATTR_manip_drag_xy hand 0 0 -1 1 -1 1 "
                                   "sim/cockpit2/controls/yoke_roll_ratio "
                                   "sim/cockpit2/controls/yoke_pitch_ratio "
                                   "Pilot Yoke"]),
            Manipulator(type="drag_xy",
                        params=("sim/cockpit2/controls/yoke_roll_ratio",
                                "sim/cockpit2/controls/yoke_pitch_ratio"),
                        raw_lines=["ATTR_manip_drag_xy hand 0 0 -1 1 -1 1 "
                                   "sim/cockpit2/controls/yoke_roll_ratio "
                                   "sim/cockpit2/controls/yoke_pitch_ratio "
                                   "CoPilot Yoke"]),
        ]
        index = vrconfig.manip_index([("a.obj", records[0]),
                                      ("b.obj", records[1])])
        vr = _synthetic(
            "BEGIN_MANIP drag_xy sim/cockpit2/controls/yoke_roll_ratio "
            "sim/cockpit2/controls/yoke_pitch_ratio\n"
            "END_MANIP\n")
        vrconfig.resolve(vr, index)
        self.assertEqual(vr.manips[0].sources, ["a.obj"])
        self.assertTrue(any("matches 2" in w for w in vr.warnings))
        # The tooltip disambiguates when it names exactly one candidate.
        vr2 = _synthetic(
            "BEGIN_MANIP drag_xy sim/cockpit2/controls/yoke_roll_ratio "
            "sim/cockpit2/controls/yoke_pitch_ratio CoPilot Yoke\n"
            "END_MANIP\n")
        vrconfig.resolve(vr2, index)
        self.assertEqual(vr2.manips[0].sources, ["b.obj"])


@unittest.skipUnless(os.path.isfile(H145_VR) and os.path.isfile(H145_ACF),
                     "H145 staging absent")
class TestVrconfigRealH145(unittest.TestCase):
    def test_h145(self):
        # T-real-1: 2 hotspots, 34 manips; Pilot's Seat camera at
        # Blender (0.39, -1.3557, 0.0128); CoPilot AABB dropped with a
        # warning; stored text byte-identical; origin kind cg.
        acf = parse_acf(H145_ACF)
        self.assertEqual(acf.cg, (0.0, -1.5, 12.649999619))
        vr = vrconfig.parse(H145_VR)
        self.assertTrue(vr.header_valid)
        self.assertEqual(len(vr.hotspots), 2)
        self.assertEqual(len(vr.manips), 34)
        origin = vr.origin(acf.cg)
        self.assertEqual(origin["kind"], "cg")
        pilot = vr.hotspots[0]
        self.assertEqual(pilot.name, "Pilot's Seat")
        bl = vrconfig.to_bl(vr.hotspot_xyz(pilot, origin))
        self.assertAlmostEqual(bl[0], 0.39, places=4)
        self.assertAlmostEqual(bl[1], -1.3557, places=4)
        self.assertAlmostEqual(bl[2], 0.0128, places=4)
        copilot = vr.hotspots[1]
        self.assertIsNone(copilot.aabb)
        self.assertTrue(any("-2.8." in w for w in vr.warnings))
        raw = open(H145_VR, "rb").read().decode("utf-8")
        self.assertEqual(vr.text(), raw)
        self.assertFalse(vr.trailing)
        # The cyclic stick block carries a live YOKE_MANIP_ROTATE.
        stick = vr.manips[0]
        self.assertEqual(stick.type, "drag_xy")
        self.assertIsNotNone(stick.yoke)


@unittest.skipUnless(os.path.isfile(LU737_VR) and os.path.isfile(LU737_ACF),
                     "Level Up 737 staging absent")
class TestVrconfigReal737(unittest.TestCase):
    def test_737_80ng(self):
        # T-real-2: 2 hotspots, 75 manips (commented-out blocks skipped);
        # CRLF preserved; YOKE_MANIP_ROTATE stored raw.
        acf = parse_acf(LU737_ACF)
        self.assertEqual(acf.cg, (0.0, -0.949999988, 60.330001831))
        vr = vrconfig.parse(LU737_VR)
        self.assertTrue(vr.header_valid)
        self.assertEqual(len(vr.hotspots), 2)
        self.assertEqual(len(vr.manips), 75)
        self.assertEqual(vr.ending, "\r\n")
        self.assertTrue(vr.trailing)
        raw = open(LU737_VR, "rb").read().decode("utf-8")
        self.assertEqual(vr.text(), raw)
        yokes = [m for m in vr.manips if m.yoke]
        self.assertEqual(len(yokes), 1)
        self.assertTrue(yokes[0].yoke.startswith("YOKE_MANIP_ROTATE"))

    def test_other_variants(self):
        # T-real-5: each variant finds its own stem-matched vrconfig.
        for stem in LU737_VARIANTS:
            path = os.path.join(AIRCRAFT_DIR, "lu737", stem + "_vrconfig.txt")
            with self.subTest(stem=stem):
                self.assertTrue(os.path.isfile(path), path)
                vr = vrconfig.parse(path)
                self.assertTrue(vr.header_valid)
                self.assertEqual(len(vr.hotspots), 2)
                self.assertEqual(len(vr.manips), 75)


if __name__ == "__main__":
    unittest.main()
