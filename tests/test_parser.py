"""Pure-Python unit tests for the OBJ8 parser (no Blender required).

Run with:  python -m unittest discover -s tests -p "test_*.py" -v
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from xplane_obj_importer.parser import (  # noqa: E402
    IDENTITY,
    XPlaneObjError,
    _detect_import_settings,
    acf_offset_matrix,
    mat_inverse_rigid,
    mat_mul,
    mat_rotation,
    mat_translation,
    parse_acf,
    parse_xplane_obj,
)
import xplane_obj_importer.parser as parser_module  # noqa: E402

HEADER = "I\n800\nOBJ\n"


def vt(x, y, z, nx=0.0, ny=0.0, nz=1.0, u=0.0, v=0.0):
    return f"VT {x} {y} {z} {nx} {ny} {nz} {u} {v}\n"


class TempObj:
    def __init__(self, text: str, encoding: str = "utf-8"):
        self.text = text
        self.encoding = encoding

    def __enter__(self):
        fd, self.path = tempfile.mkstemp(suffix=".obj")
        with os.fdopen(fd, "wb") as handle:
            handle.write(self.text.encode(self.encoding))
        return self.path

    def __exit__(self, *exc):
        try:
            os.remove(self.path)
        except OSError:
            pass


def tri_corners(parsed, tri=0):
    p = parsed.positions
    o = tri * 9
    return [(p[o], p[o + 1], p[o + 2]), (p[o + 3], p[o + 4], p[o + 5]), (p[o + 6], p[o + 7], p[o + 8])]


def tri_normals(parsed, tri=0):
    n = parsed.normals
    o = tri * 9
    return [(n[o], n[o + 1], n[o + 2]), (n[o + 3], n[o + 4], n[o + 5]), (n[o + 6], n[o + 7], n[o + 8])]


def tri_uvs(parsed, tri=0):
    u = parsed.uvs
    o = tri * 6
    return [(u[o], u[o + 1]), (u[o + 2], u[o + 3]), (u[o + 4], u[o + 5])]


def make_single_triangle(extra_before="", extra_after="", normal=(0.0, 1.0, 0.0), uv=((0.1, 0.2), (0.3, 0.4), (0.5, 0.6))):
    """One triangle in the X=0 plane whose front faces +X in X-Plane.

    File vertex order: A=(0,0,0), C=(0,0,1), B=(0,1,0).  Seen from +X
    (looking toward -X, with +Y up and +Z to the left) that order is
    clockwise, so +X is the front face in X-Plane.  The importer reverses
    the winding to A, B, C; in Blender (x, -z, y) that is
    A=(0,0,0), B=(0,0,1), C=(0,-1,0), whose right-hand normal is +X too.
    """
    text = HEADER
    text += "POINT_COUNTS 3 0 0 3\n"
    text += extra_before
    # Vertex normals are +X in X-Plane.
    text += vt(0, 0, 0, normal[0], normal[1], normal[2], uv[0][0], uv[0][1])
    text += vt(0, 0, 1, normal[0], normal[1], normal[2], uv[1][0], uv[1][1])
    text += vt(0, 1, 0, normal[0], normal[1], normal[2], uv[2][0], uv[2][1])
    text += "IDX10 0 1 2\n"
    text += extra_after
    text += "TRIS 0 3\n"
    return text


class HeaderTests(unittest.TestCase):
    def test_rejects_wavefront_obj(self):
        with TempObj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n") as path:
            with self.assertRaises(XPlaneObjError) as ctx:
                parse_xplane_obj(path)
            self.assertIn("OBJ8", str(ctx.exception))

    def test_rejects_empty_and_garbage(self):
        for text in ("", "hello\n", "I\n800\nNOTOBJ\n", "I\n0\nOBJ\n", "B\n800\nOBJ\n"):
            with TempObj(text) as path:
                with self.assertRaises(XPlaneObjError):
                    parse_xplane_obj(path)

    def test_accepts_a_and_i_headers(self):
        for letter in ("I", "A"):
            text = HEADER.replace("I\n", letter + "\n", 1) + make_single_triangle()[len(HEADER):]
            with TempObj(text) as path:
                parsed = parse_xplane_obj(path)
                self.assertEqual(parsed.header_letter, letter)
                self.assertEqual(parsed.version, 800)
                self.assertEqual(parsed.emitted_triangles, 1)


class GeometryTests(unittest.TestCase):
    def test_coordinates_winding_uv_and_normals(self):
        text = make_single_triangle(normal=(1.0, 0.0, 0.0))
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.emitted_triangles, 1)
        self.assertEqual(parsed.skipped_degenerate_triangles, 0)
        # X-Plane A, C, B -> Blender (x, -z, y) A, B, C
        corners = tri_corners(parsed)
        self.assertEqual(corners[0], (0.0, 0.0, 0.0))   # A
        self.assertEqual(corners[1], (0.0, 0.0, 1.0))   # B (third VT)
        self.assertEqual(corners[2], (0.0, -1.0, 0.0))  # C (second VT)
        # Winding reversed: geometric normal = +X (Blender)
        e1 = (corners[1][0] - corners[0][0], corners[1][1] - corners[0][1], corners[1][2] - corners[0][2])
        e2 = (corners[2][0] - corners[0][0], corners[2][1] - corners[0][1], corners[2][2] - corners[0][2])
        gn = (
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        )
        self.assertAlmostEqual(gn[0], 1.0)
        self.assertAlmostEqual(gn[1], 0.0)
        self.assertAlmostEqual(gn[2], 0.0)
        # Vertex normals +X in X-Plane stay +X in Blender.
        for n in tri_normals(parsed):
            self.assertAlmostEqual(n[0], 1.0)
            self.assertAlmostEqual(n[1], 0.0)
            self.assertAlmostEqual(n[2], 0.0)
        # UV follows the reordered corners: A, C, B. Not vertically flipped.
        for got, want in zip(tri_uvs(parsed), [(0.1, 0.2), (0.5, 0.6), (0.3, 0.4)]):
            self.assertAlmostEqual(got[0], want[0], places=6)
            self.assertAlmostEqual(got[1], want[1], places=6)

    def test_scale_is_one_and_bounds(self):
        text = HEADER + vt(1, 2, 3) + vt(4, 5, 6) + vt(1, 5, 3) + "IDX 0\nIDX 1\nIDX 2\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        lo, hi = parsed.bounds
        # (x, -z, y)
        self.assertEqual(lo, (1.0, -6.0, 2.0))
        self.assertEqual(hi, (4.0, -3.0, 5.0))

    def test_idx10_and_line_continuation_format(self):
        text = HEADER
        for i in range(10):
            text += vt(i, i % 2, 1)
        text += "IDX10 " + " ".join(str(i) for i in range(10)) + "\n"
        text += "TRIS 0 3\nTRIS 3 3\nTRIS 6 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.vertex_count, 10)
        self.assertEqual(parsed.index_count, 10)
        self.assertEqual(parsed.emitted_triangles, 3)

    def test_zero_vertex_normals_use_geometric_normal(self):
        text = make_single_triangle(normal=(0.0, 0.0, 0.0))
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        for n in tri_normals(parsed):
            self.assertAlmostEqual(n[0], 1.0)
            self.assertAlmostEqual(n[1], 0.0)
            self.assertAlmostEqual(n[2], 0.0)

    def test_normals_are_normalized(self):
        text = make_single_triangle(normal=(3.0, 0.0, 4.0))
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        # X-Plane normal (3,0,4) -> Blender (3,-4,0) -> normalized (0.6,-0.8,0)
        for n in tri_normals(parsed):
            self.assertAlmostEqual(n[0], 0.6)
            self.assertAlmostEqual(n[1], -0.8)
            self.assertAlmostEqual(n[2], 0.0)

    def test_degenerate_and_invalid_triangles_are_skipped(self):
        text = HEADER
        text += vt(0, 0, 0) + vt(1, 0, 0) + vt(0, 1, 0)  # valid
        text += vt(2, 0, 0) + vt(2, 0, 0) + vt(2, 1, 0)  # repeated position
        text += vt(3, 0, 0) + vt(3, 1, 0) + vt(3, 2, 0)  # collinear
        text += "IDX 0\nIDX 1\nIDX 2\nIDX 3\nIDX 4\nIDX 5\nIDX 6\nIDX 7\nIDX 8\nIDX 0\nIDX 1\nIDX 99\n"
        text += "TRIS 0 12\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.emitted_triangles, 1)
        self.assertEqual(parsed.skipped_degenerate_triangles, 2)
        self.assertEqual(parsed.skipped_invalid_triangles, 1)

    def test_collinear_sliver_triangle_is_skipped_in_rig_mode_too(self):
        # Regression for the two SF-50 gear.obj slivers (VT 507/444/445 and
        # 520/457/437): three corners on one straight line have zero area
        # in the modelled frame, so Blender cannot build a polygon from
        # them.  The importer drops them in every mode; a re-export
        # therefore cannot contain them either.  This is correct behaviour,
        # not a triangle loss -- the faces are invisible in X-Plane too.
        text = HEADER
        text += vt(0, 0, 0) + vt(0.007767, 0, 0) + vt(-0.007767, 0, 0)
        text += "IDX 0\nIDX 1\nIDX 2\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
            rig = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(parsed.emitted_triangles, 0)
        self.assertEqual(parsed.skipped_degenerate_triangles, 1)
        self.assertEqual(rig.emitted_triangles, 0)
        self.assertEqual(rig.skipped_degenerate_triangles, 1)

    def test_tris_out_of_range_clipped_and_not_multiple_of_three(self):
        text = make_single_triangle()
        text = text.replace("TRIS 0 3\n", "TRIS 0 4\nTRIS 0 30\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.emitted_triangles, 2)
        self.assertTrue(any("multiple of 3" in w for w in parsed.warnings))
        self.assertTrue(any("exceeds the index table" in w for w in parsed.warnings))

    def test_latin1_fallback(self):
        text = make_single_triangle(extra_before="TEXTURE avi\xe3o.png\n")
        with TempObj(text, encoding="latin-1") as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.encoding, "latin-1")
        self.assertEqual(parsed.material_specs[0].base_texture, "avi\xe3o.png")


class LodAndVisibilityTests(unittest.TestCase):
    def build_lod_file(self, disabled_before=True):
        text = HEADER
        # Geometry before any LOD belongs to the always-visible base.
        text += vt(0, 0, 0) + vt(0, 1, 0) + vt(0, 0, 1)   # v0-v2  (base)
        text += vt(1, 0, 0) + vt(1, 1, 0) + vt(1, 0, 1)   # v3-v5  (LOD 1)
        text += vt(2, 0, 0) + vt(2, 1, 0) + vt(2, 0, 1)   # v6-v8  (LOD 2)
        text += vt(3, 0, 0) + vt(3, 1, 0) + vt(3, 0, 1)   # v9-v11 (LOD 3)
        text += "IDX10 0 1 2 3 4 5 6 7 8 9 10 11\n"
        # pre-LOD triangle uses v0..v2, LOD1 v3..v5, LOD2 v6..v8, LOD3 v9..v11
        text += "TRIS 0 3\n"            # pre-LOD: kept
        text += "ATTR_LOD 0 100\n"
        text += "TRIS 3 3\n"            # first LOD: kept
        text += "ATTR_LOD 100 500\n"
        text += "TRIS 6 3\n"            # second LOD: skipped
        text += "ATTR_LOD 500 5000\n"
        text += "TRIS 9 3\n"            # third LOD: skipped
        return text

    def test_all_lods_up_to_four_are_kept(self):
        # 0.12.0 (B1): secondary LODs import now — 0.11.0 kept only
        # the first LOD and skipped the rest.  Pre-LOD geometry + the
        # first ATTR_LOD are both LOD 0; each further ATTR_LOD is the
        # next LOD index.
        with TempObj(self.build_lod_file()) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.emitted_triangles, 4)
        self.assertEqual(parsed.skipped_lod_triangles, 0)
        self.assertEqual([(l.near, l.far) for l in parsed.lods], [(0, 100), (100, 500), (500, 5000)])
        self.assertEqual(list(parsed.lod_tri), [0, 0, 1, 2])
        xs = sorted({round(tri_corners(parsed, t)[0][0], 3) for t in range(4)})
        self.assertEqual(xs, [0.0, 1.0, 2.0, 3.0])

    def test_lod_geometry_is_first_not_nearest_numeric(self):
        # The "first" LOD block wins even if another block has a smaller near value.
        text = self.build_lod_file().replace("ATTR_LOD 0 100\n", "ATTR_LOD 5 100\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.emitted_triangles, 4)
        self.assertEqual(parsed.skipped_lod_triangles, 0)
        # First LOD near != 0 warns (the spec requires near 0).
        self.assertTrue(any("near" in w for w in parsed.warnings), parsed.warnings)

    def test_draw_disable_hides_and_option_includes(self):
        base = HEADER
        base += vt(0, 0, 0) + vt(1, 0, 0) + vt(0, 1, 0)
        base += vt(2, 0, 0) + vt(3, 0, 0) + vt(2, 1, 0)
        base += "IDX10 0 1 2 3 4 5\n"
        base += "ATTR_draw_disable\nTRIS 0 3\nATTR_draw_enable\nTRIS 3 3\n"
        base += "ATTR_draw_disable\nTRIS 3 3\n"  # stays disabled at EOF
        with TempObj(base) as path:
            parsed = parse_xplane_obj(path)
            included = parse_xplane_obj(path, include_hidden=True)
        self.assertEqual(parsed.emitted_triangles, 1)
        self.assertEqual(parsed.skipped_hidden_triangles, 2)
        self.assertEqual(included.emitted_triangles, 3)
        self.assertEqual(included.skipped_hidden_triangles, 0)

    def test_material_state_changes_inside_hidden_block_still_apply(self):
        # X-Plane keeps processing attributes even while drawing is disabled.
        text = HEADER
        text += "TEXTURE a.png\n"
        text += vt(0, 0, 0) + vt(0, 1, 0) + vt(0, 0, 1)
        text += vt(5, 0, 0) + vt(5, 1, 0) + vt(5, 0, 1)
        text += "IDX10 0 1 2 3 4 5\n"
        text += "TRIS 0 3\n"
        text += "ATTR_draw_disable\nATTR_diffuse_rgb 0.5 0.25 0.125\nATTR_no_cull\nATTR_cockpit\nTRIS 3 3\n"
        text += "ATTR_draw_enable\nTRIS 3 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.emitted_triangles, 2)
        self.assertEqual(parsed.skipped_hidden_triangles, 1)
        self.assertEqual(len(parsed.material_specs), 2)
        first, second = parsed.material_specs
        self.assertEqual(first.diffuse, (1.0, 1.0, 1.0))
        self.assertTrue(first.cull)
        self.assertIsNone(first.cockpit_mode)
        self.assertEqual(second.diffuse, (0.5, 0.25, 0.125))
        self.assertFalse(second.cull)
        self.assertEqual(second.cockpit_mode, "cockpit")
        self.assertEqual(list(parsed.face_materials), [0, 1])

    def test_other_geometry_types_ignored(self):
        # 0.12.0 (B2): LINES is parsed now (one LineCommand), not
        # unknown — LIGHTS stays header metadata (ignored).
        text = make_single_triangle()
        text = text.replace("TRIS 0 3\n", "LINES 0 2\nLIGHTS 0 1\nEMITTER 0 1 0 0 0 0 0 1\nTRIS 0 3\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.emitted_triangles, 1)
        self.assertEqual(parsed.unknown_commands, {})
        self.assertEqual(len(parsed.line_commands), 1)
        self.assertEqual((parsed.line_commands[0].offset,
                          parsed.line_commands[0].count), (0, 2))


class MaterialTests(unittest.TestCase):
    def parse_with(self, prefix, tri_text=None):
        text = HEADER + prefix + (tri_text or (vt(0, 0, 0) + vt(0, 1, 0) + vt(0, 0, 1) + "IDX10 0 1 2\nTRIS 0 3\n"))
        with TempObj(text) as path:
            return parse_xplane_obj(path)

    def test_textures_and_map(self):
        # 0.12.0 (C4): TEXTURE_MAP normal is its own slot now
        # (map_normal_texture) — TEXTURE_NORMAL stays in normal_texture.
        p = self.parse_with(
            "TEXTURE  base.png \nTEXTURE_LIT base_LIT.png\nTEXTURE_MAP normal base_NRM.png\n"
        )
        m = p.material_specs[0]
        self.assertEqual(m.base_texture, "base.png")
        self.assertEqual(m.lit_texture, "base_LIT.png")
        self.assertIsNone(m.normal_texture)
        self.assertEqual(m.map_normal_texture, "base_NRM.png")
        self.assertEqual(m.blend_mode, "blend")

    def test_texture_normal_and_gloss_map(self):
        # 0.12.0 (C4): TEXTURE_MAP material_gloss is its own slot
        # (material_gloss_texture); gloss keeps gloss_texture.
        p = self.parse_with("TEXTURE a.png\nTEXTURE_NORMAL a_n.png\nTEXTURE_MAP material_gloss a_g.png\n")
        m = p.material_specs[0]
        self.assertEqual(m.normal_texture, "a_n.png")
        self.assertEqual(m.material_gloss_texture, "a_g.png")
        self.assertIsNone(m.gloss_texture)

    def test_unknown_texture_map_usage_warns(self):
        p = self.parse_with("TEXTURE a.png\nTEXTURE_MAP weird a.png\n")
        self.assertEqual(p.material_specs[0].normal_texture, None)
        self.assertTrue(any("TEXTURE_MAP" in w for w in p.warnings))

    def test_no_blend_and_cutoff(self):
        p = self.parse_with("TEXTURE a.png\nATTR_no_blend 0.3\n")
        m = p.material_specs[0]
        self.assertEqual(m.blend_mode, "no_blend")
        self.assertAlmostEqual(m.alpha_cutoff, 0.3)
        p = self.parse_with("TEXTURE a.png\nGLOBAL_no_blend 0.25\n")
        m = p.material_specs[0]
        self.assertEqual(m.blend_mode, "no_blend")
        self.assertAlmostEqual(m.alpha_cutoff, 0.25)
        p = self.parse_with("GLOBAL_no_blend 0.25\nTEXTURE a.png\nATTR_blend\n")
        self.assertEqual(p.material_specs[0].blend_mode, "blend")
        # ATTR_reset does not change blending.
        p = self.parse_with("GLOBAL_no_blend 0.25\nATTR_reset\nTEXTURE a.png\n")
        self.assertEqual(p.material_specs[0].blend_mode, "no_blend")

    def test_blend_glass(self):
        p = self.parse_with("BLEND_GLASS\nTEXTURE a.png\n")
        self.assertEqual(p.material_specs[0].blend_mode, "glass")

    def test_diffuse_emission_shiny_cull_metalness(self):
        p = self.parse_with(
            "TEXTURE a.png\nGLOBAL_specular 0.4\nNORMAL_METALNESS\n"
            "ATTR_diffuse_rgb 0.2 0.3 0.4\nATTR_emission_rgb 0.1 0.2 0.3\nATTR_shiny_rat 0.7\nATTR_no_cull\n"
        )
        m = p.material_specs[0]
        self.assertEqual(m.diffuse, (0.2, 0.3, 0.4))
        self.assertEqual(m.emission, (0.1, 0.2, 0.3))
        self.assertAlmostEqual(m.shiny, 0.7)
        self.assertAlmostEqual(m.specular, 0.4)
        self.assertFalse(m.cull)
        self.assertTrue(m.metalness)

    def test_attr_reset_restores_material_only(self):
        p = self.parse_with(
            "TEXTURE a.png\nATTR_diffuse_rgb 0.2 0.2 0.2\nATTR_emission_rgb 1 0 0\nATTR_shiny_rat 0.8\n"
            "ATTR_no_cull\nATTR_no_blend\nATTR_cockpit_region 0\nATTR_reset\nATTR_no_cockpit\n"
        )
        m = p.material_specs[0]
        self.assertEqual(m.diffuse, (1.0, 1.0, 1.0))
        self.assertEqual(m.emission, (0.0, 0.0, 0.0))
        self.assertEqual(m.shiny, 0.0)
        # Everything else is a separate state category.
        self.assertFalse(m.cull)
        self.assertEqual(m.blend_mode, "no_blend")
        self.assertEqual(m.base_texture, "a.png")
        self.assertIsNone(m.cockpit_mode)

    def test_cockpit_modes(self):
        for command, expected in (
            ("ATTR_cockpit", "cockpit"),
            ("ATTR_cockpit_region 2", "region"),
            ("ATTR_cockpit_lit_only", "lit_only"),
            ("ATTR_cockpit_device CDU739_1 0 10 1", None),
        ):
            p = self.parse_with(f"TEXTURE a.png\n{command}\n")
            self.assertEqual(p.material_specs[0].cockpit_mode, expected, command)
        p = self.parse_with("ATTR_cockpit\nATTR_no_cockpit\nTEXTURE a.png\n")
        self.assertIsNone(p.material_specs[0].cockpit_mode)
        self.assertTrue(self.parse_with("ATTR_cockpit\nTEXTURE a.png\n").material_specs[0].is_dynamic_panel)
        self.assertFalse(self.parse_with("ATTR_cockpit_lit_only\nTEXTURE a.png\n").material_specs[0].is_dynamic_panel)

    def test_cockpit_region_number_is_kept(self):
        p = self.parse_with("TEXTURE a.png\nATTR_cockpit_region 2\n")
        self.assertEqual(p.material_specs[0].cockpit_mode, "region")
        self.assertEqual(p.material_specs[0].cockpit_region, 2)
        # Bare ATTR_cockpit_region means region 0 / no number.
        p = self.parse_with("TEXTURE a.png\nATTR_cockpit_region\n")
        self.assertEqual(p.material_specs[0].cockpit_mode, "region")
        self.assertIsNone(p.material_specs[0].cockpit_region)
        p = self.parse_with("TEXTURE a.png\nATTR_cockpit_region 2\nATTR_no_cockpit\n")
        self.assertIsNone(p.material_specs[0].cockpit_mode)
        self.assertIsNone(p.material_specs[0].cockpit_region)

    def test_shadow_blend_is_kept_distinct_from_blend(self):
        p = self.parse_with("TEXTURE a.png\nATTR_shadow_blend 0.5\n")
        self.assertEqual(p.material_specs[0].blend_mode, "shadow")
        self.assertAlmostEqual(p.material_specs[0].alpha_cutoff, 0.5)
        p = self.parse_with("TEXTURE a.png\nATTR_shadow_blend\nATTR_blend\n")
        self.assertEqual(p.material_specs[0].blend_mode, "blend")
        p = self.parse_with("TEXTURE a.png\nATTR_shadow_blend\nATTR_no_blend\n")
        self.assertEqual(p.material_specs[0].blend_mode, "no_blend")

    def test_materials_are_deduplicated(self):
        text = HEADER + "TEXTURE a.png\n"
        text += vt(0, 0, 0) + vt(0, 1, 0) + vt(0, 0, 1) + vt(5, 0, 0) + vt(5, 1, 0) + vt(5, 0, 1)
        text += "IDX10 0 1 2 3 4 5\nTRIS 0 3\nATTR_no_cull\nTRIS 3 3\nATTR_cull\nTRIS 0 3\n"
        with TempObj(text) as path:
            p = parse_xplane_obj(path)
        self.assertEqual(len(p.material_specs), 2)
        self.assertEqual(list(p.face_materials), [0, 1, 0])

    def test_unknown_commands_are_reported_not_fatal(self):
        p = self.parse_with("SOME_NEW_COMMAND 1 2 3\nTEXTURE a.png\nWEATHER foo\n")
        self.assertEqual(p.unknown_commands, {"SOME_NEW_COMMAND": 1})
        self.assertIn("WEATHER", p.ignored_commands)


class AnimationTests(unittest.TestCase):
    @staticmethod
    def _rounded_corners(parsed):
        return {
            tuple(round(v, 3) + 0.0 for v in corner)
            for corner in tri_corners(parsed)
        }

    def test_static_translation_moves_triangle(self):
        # Constant ANIM_trans (v1 == v2) must place the part.
        text = make_single_triangle()
        text = text.replace("TRIS 0 3\n", "ANIM_begin\nANIM_trans 10 20 30 10 20 30 0 1 sim/test\nTRIS 0 3\nANIM_end\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        # (10,20,30) in X-Plane -> Blender (10, -30, 20)
        self.assertEqual(tri_corners(parsed)[0], (10.0, -30.0, 20.0))

    def test_positions_do_not_leak_after_anim_end(self):
        text = HEADER
        text += vt(0, 0, 0) + vt(0, 1, 0) + vt(0, 0, 1)
        text += vt(5, 0, 0) + vt(5, 1, 0) + vt(5, 0, 1)
        text += "IDX10 0 1 2 3 4 5\n"
        text += "ANIM_begin\nANIM_trans 100 0 0 100 0 0 0 1 sim/test\nTRIS 0 3\nANIM_end\nTRIS 3 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(tri_corners(parsed, 0)[0][0], 100.0)
        self.assertEqual(tri_corners(parsed, 1)[0][0], 5.0)

    def test_can_disable_animation_pose(self):
        text = make_single_triangle()
        text = text.replace("TRIS 0 3\n", "ANIM_begin\nANIM_trans 10 0 0 10 0 0 0 1 sim/test\nTRIS 0 3\nANIM_end\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path, apply_animation_pose=False)
        self.assertEqual(tri_corners(parsed)[0], (0.0, 0.0, 0.0))

    def test_static_rotation_about_x_axis(self):
        # +90 deg about +X in X-Plane: (x, y, z) -> (x, -z, y)
        # A triangle at (0, 10, 0) rotated +90 about X becomes (0, 0, 10).
        text = HEADER
        text += vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0)
        text += "IDX10 0 1 2\n"
        text += "ANIM_begin\nANIM_rotate 1 0 0 90 90 0 1 sim/test\nTRIS 0 3\nANIM_end\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        # (0,0,10) X-Plane -> Blender (0, -10, 0)
        self.assertAlmostEqual(tri_corners(parsed)[0][0], 0.0)
        self.assertAlmostEqual(tri_corners(parsed)[0][1], -10.0)
        self.assertAlmostEqual(tri_corners(parsed)[0][2], 0.0)
        # Vertex normal (0,0,1) -> rotated to (0,-1,0) -> Blender (0,0,-1)
        n = tri_normals(parsed)[0]
        self.assertAlmostEqual(n[0], 0.0)
        self.assertAlmostEqual(n[1], 0.0)
        self.assertAlmostEqual(n[2], -1.0)

    def test_rotation_interpolates_linearly(self):
        # r1=0 at v1=0, r2=90 at v2=1 -> at dataref 0 the angle is 0.
        text = make_single_triangle()
        text = text.replace("TRIS 0 3\n", "ANIM_begin\nANIM_rotate 0 0 1 0 90 0 1 sim/test\nTRIS 0 3\nANIM_end\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(tri_corners(parsed)[0], (0.0, 0.0, 0.0))
        # Same command but calibrated from -1: at 0 the angle is 45 degrees.
        text = make_single_triangle()
        text = text.replace("TRIS 0 3\n", "ANIM_begin\nANIM_rotate 0 0 1 0 90 -1 1 sim/test\nTRIS 0 3\nANIM_end\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        # +45 deg about X-Plane +Z: (x,y,z) -> (x cos - y sin, x sin + y cos, z)
        # B=(0,1,0) -> (-s, c, 0) in X-Plane -> Blender (-s, 0, c)
        c1 = tri_corners(parsed)[1]
        self.assertAlmostEqual(c1[0], -math.sqrt(0.5), places=5)
        self.assertAlmostEqual(c1[1], 0.0, places=5)
        self.assertAlmostEqual(c1[2], math.sqrt(0.5), places=5)

    def test_existing_corpus_calibration_negative_range(self):
        # r1=1.00, r2=-1.00, v1=-1.0, v2=1.0 -> at dataref 0 angle is 0 (identity).
        text = make_single_triangle()
        text = text.replace("TRIS 0 3\n", "ANIM_begin\nANIM_rotate -0.9640 -0.0001 0.2660 1.00 -1.00 -1.0 1 sim/test\nTRIS 0 3\nANIM_end\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(tri_corners(parsed)[0], (0.0, 0.0, 0.0))
        self.assertEqual(tri_corners(parsed)[1], (0.0, 0.0, 1.0))

    def test_keyed_rotation_varying_uses_dataref_zero_by_default(self):
        # OBJ8 semantics: the mesh is stored in the dataref-zero frame, so the
        # default pose evaluates a varying keyed curve at dataref 0.
        # keys: 0->90, 0.2->0, 1->0 -> rest pose is 90 deg, same as
        # animation_value=0.  animation_value=1 gives the other end (0 deg).
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        text += "ANIM_begin\nANIM_rotate_begin 1 0 0 sim/test\nANIM_rotate_key 0 90\nANIM_rotate_key 0.2 0\nANIM_rotate_key 1 0\nANIM_rotate_end\nTRIS 0 3\nANIM_end\n"
        with TempObj(text) as path:
            rest = parse_xplane_obj(path)
        # (0, 10, 0) XP rotated +90 about XP X -> (0, 0, 10) XP -> Blender (0, -10, 0)
        self.assertAlmostEqual(tri_corners(rest)[0][1], -10.0, places=5)
        self.assertAlmostEqual(tri_corners(rest)[0][2], 0.0, places=5)
        self.assertEqual(rest.evaluated_keyframe_blocks, 1)

        with TempObj(text) as path:
            at0 = parse_xplane_obj(path, animation_value=0.0)
        self.assertEqual(tri_corners(at0), tri_corners(rest))

        with TempObj(text) as path:
            at1 = parse_xplane_obj(path, animation_value=1.0)
        # 0 deg: (0, 10, 0) XP -> Blender (0, 0, 10), unchanged.
        self.assertEqual(tri_corners(at1)[0], (0.0, 0.0, 10.0))

        # Dataref 0 outside the key range: extrapolate from the first two keys.
        # keys: 10->0, 20->90 -> at 0 angle = -90.
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        text += "ANIM_begin\nANIM_rotate_begin 0 0 1 sim/test\nANIM_rotate_key 10 0\nANIM_rotate_key 20 90\nANIM_rotate_end\nTRIS 0 3\nANIM_end\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path, animation_value=0.0)
        # -90 deg about XP +Z: (x,y,z) -> (y, -x, z). v2=(1,10,0) -> (10,-1,0) -> Blender (10,0,-1)
        self.assertAlmostEqual(tri_corners(parsed)[1][0], 10.0, places=5)
        self.assertAlmostEqual(tri_corners(parsed)[0][0], 10.0, places=5)

    def test_constant_keyed_rotation_and_translation_fold_by_default(self):
        # Like ModelConverterX, keys that never vary are invariant and behave
        # as static transforms even without an animation_value.
        rot_text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        rot_text += (
            "ANIM_begin\n"
            "ANIM_rotate_begin 1 0 0 sim/test\n"
            "ANIM_rotate_key -1 90\nANIM_rotate_key 0 90\nANIM_rotate_key 1 90\n"
            "ANIM_rotate_end\nTRIS 0 3\nANIM_end\n"
        )
        trans_text = make_single_triangle().replace(
            "TRIS 0 3\n",
            "ANIM_begin\n"
            "ANIM_trans_begin sim/test\n"
            "ANIM_trans_key -1 1 2 3\nANIM_trans_key 1 1 2 3\n"
            "ANIM_trans_end\nTRIS 0 3\nANIM_end\n",
        )
        for value in (None, 0.5):
            with TempObj(rot_text) as path:
                parsed = parse_xplane_obj(path, animation_value=value)
            self.assertAlmostEqual(tri_corners(parsed)[0][1], -10.0, places=5)
            self.assertAlmostEqual(tri_corners(parsed)[0][2], 0.0, places=5)
            self.assertEqual(parsed.evaluated_keyframe_blocks, 1)
            with TempObj(trans_text) as path:
                parsed = parse_xplane_obj(path, animation_value=value)
            self.assertEqual(tri_corners(parsed)[0], (1.0, -3.0, 2.0))
            self.assertEqual(parsed.evaluated_keyframe_blocks, 1)

    def test_keyed_block_inserted_at_begin_position_in_command_order(self):
        # T(1,0,0) -> [keyed Rz(90) inserted here] -> T(0,1,0), all
        # post-multiplied in file order: M = T1 @ Rz @ T2.  The origin goes
        # through T2 to (0,1,0), rotates to (-1,0,0), then T1 -> (0,0,0).
        # Applying the keyed rotation at ANIM_rotate_end instead would give
        # T1 @ T2 @ Rz -> (1,1,0) XP -> Blender (1,0,1).
        text = make_single_triangle()
        text = text.replace(
            "TRIS 0 3\n",
            "ANIM_begin\n"
            "ANIM_trans 1 0 0 1 0 0 0 1 d\n"
            "ANIM_rotate_begin 0 0 1 d\n"
            "ANIM_rotate_key 0 90\nANIM_rotate_key 1 90\n"
            "ANIM_rotate_end\n"
            "ANIM_trans 0 1 0 0 1 0 0 1 d\n"
            "TRIS 0 3\nANIM_end\n",
        )
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        c0 = tri_corners(parsed)[0]
        self.assertAlmostEqual(c0[0], 0.0, places=5)
        self.assertAlmostEqual(c0[1], 0.0, places=5)
        self.assertAlmostEqual(c0[2], 0.0, places=5)

    def test_keyed_translation_varying_uses_dataref_zero_by_default(self):
        # Varying keyed translations also follow the dataref-zero rest frame
        # (trim, suspension, slat/flap translation keys).
        text = make_single_triangle()
        text = text.replace(
            "TRIS 0 3\n",
            "ANIM_begin\nANIM_trans_begin sim/test\nANIM_trans_key 0 0.1 0.2 0.3\nANIM_trans_key 1 0.5 0.6 0.7\nANIM_trans_end\nTRIS 0 3\nANIM_end\n",
        )
        with TempObj(text) as path:
            rest = parse_xplane_obj(path)
        self.assertEqual(tuple(round(v, 4) for v in tri_corners(rest)[0]), (0.1, -0.3, 0.2))
        self.assertEqual(rest.keyframe_blocks, 1)
        self.assertEqual(rest.evaluated_keyframe_blocks, 1)
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path, animation_value=0.0)
        self.assertEqual(tri_corners(parsed), tri_corners(rest))
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path, animation_value=1.0)
        self.assertEqual(tuple(round(v, 4) for v in tri_corners(parsed)[0]), (0.5, -0.7, 0.6))

    def test_large_keyed_translation_uses_dataref_zero_as_default_placement(self):
        # Fuel-cap style export: the keyed translation itself carries the base
        # position (several metres) next to a static ANIM_trans.
        text = make_single_triangle()
        text = text.replace(
            "TRIS 0 3\n",
            "ANIM_begin\n"
            "ANIM_trans 1 2 3 1 2 3 0 1 d\n"
            "ANIM_trans_begin d\n"
            "ANIM_trans_key 1 5 0 0.5\n"
            "ANIM_trans_key 0 5 0 0\n"
            "ANIM_trans_end\n"
            "TRIS 0 3\nANIM_end\n",
        )
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        # Static (1,2,3) + keyed at 0 (5,0,0) = (6,2,3) XP -> Blender (6,-3,2).
        self.assertEqual(tri_corners(parsed)[0], (6.0, -3.0, 2.0))
        self.assertEqual(parsed.keyframe_blocks, 1)
        self.assertEqual(parsed.evaluated_keyframe_blocks, 1)
        # An explicit dataref still evaluates the same keys normally.
        with TempObj(text) as path:
            at1 = parse_xplane_obj(path, animation_value=1.0)
        # (6,2,3.5) XP -> Blender (6,-3.5,2).
        self.assertEqual(tri_corners(at1)[0], (6.0, -3.5, 2.0))

    def test_gulfstream_spoiler_mounting_rotations_are_applied(self):
        # GLF650 spoiler: the mounting orientation (-26.26 deg about Y and
        # -2.79 deg about Z) lives in keyed blocks whose keys carry a tiny
        # 0.01-0.03 deg jitter, while the actual deflection is keyed about X
        # from 0 to -51 deg.  Leaving the "varying" mounting rotations out
        # (0.3.0 behaviour) twisted the spoilers into loose strips.
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        text += (
            "ANIM_begin\n"
            "ANIM_trans 3.1733301 0.27107 3.2625401 3.1733301 0.27107 3.2625401\n"
            "ANIM_rotate_begin 0 1 0 sim/flightmodel2/wing/speedbrake1_deg[1]\n"
            "ANIM_rotate_key 0 -26.260375\nANIM_rotate_key 55 -26.274698\nANIM_rotate_end\n"
            "ANIM_rotate_begin 0 0 -1 sim/flightmodel2/wing/speedbrake1_deg[1]\n"
            "ANIM_rotate_key 0 -2.7857208\nANIM_rotate_key 55 -2.8945827\nANIM_rotate_end\n"
            "ANIM_rotate_begin 1 0 0 sim/flightmodel2/wing/speedbrake1_deg[1]\n"
            "ANIM_rotate_key 0 0\nANIM_rotate_key 55 -51.019027\nANIM_rotate_end\n"
            "TRIS 0 3\nANIM_end\n"
        )
        with TempObj(text) as path:
            rest = parse_xplane_obj(path)
        self.assertEqual(rest.keyframe_blocks, 3)
        self.assertEqual(rest.evaluated_keyframe_blocks, 3)
        # Rest pose = the three keys at dataref 0, same as explicit value 0.
        # (0,10,0) -> Ry(-26.26) -> (-4.425, 10, -8.971); Rz(-2.786) ->
        # (-3.934, 10.212, -8.971); +T(3.173, 0.271, 3.263) ->
        # (-0.761, 10.483, -5.708) XP -> Blender (-0.761, 5.708, 10.483).
        def expected(angle_y, angle_z, angle_x, tx=3.1733301, ty=0.27107, tz=3.2625401):
            m = mat_mul(
                mat_translation(tx, ty, tz),
                mat_mul(
                    mat_rotation((0, 1, 0), angle_y),
                    mat_mul(
                        mat_rotation((0, 0, -1), angle_z),
                        mat_rotation((1, 0, 0), angle_x),
                    ),
                ),
            )
            # Vertex (0, 10, 0) in X-Plane -> Blender (x, -z, y).
            x = m[0] * 0.0 + m[1] * 10.0 + m[3]
            y = m[4] * 0.0 + m[5] * 10.0 + m[7]
            z = m[8] * 0.0 + m[9] * 10.0 + m[11]
            return (x, -z, y)

        # Rest pose = the three keys at dataref 0 (the mounting bias), same as
        # explicit value 0.
        rest_expected = expected(-26.260375, -2.7857208, 0.0)
        with TempObj(text) as path:
            rest_parsed = parse_xplane_obj(path)
        self.assertAlmostEqual(tri_corners(rest_parsed)[0][0], rest_expected[0], places=4)
        self.assertAlmostEqual(tri_corners(rest_parsed)[0][1], rest_expected[1], places=4)
        self.assertAlmostEqual(tri_corners(rest_parsed)[0][2], rest_expected[2], places=4)
        with TempObj(text) as path:
            at0 = parse_xplane_obj(path, animation_value=0.0)
        self.assertEqual(tri_corners(at0), tri_corners(rest_parsed))
        with TempObj(text) as path:
            at55 = parse_xplane_obj(path, animation_value=55.0)
        dep_expected = expected(-26.274698, -2.8945827, -51.019027)
        self.assertAlmostEqual(tri_corners(at55)[0][0], dep_expected[0], places=4)
        self.assertAlmostEqual(tri_corners(at55)[0][1], dep_expected[1], places=4)
        self.assertAlmostEqual(tri_corners(at55)[0][2], dep_expected[2], places=4)
        # Deploying folds the spoiler upward, far from the flush rest pose.
        self.assertGreater(
            abs(tri_corners(at55)[0][1] - tri_corners(rest_parsed)[0][1]), 1.0
        )

    def test_plugin_datarefs_use_dataref_zero_rest_frame(self):
        # FlightFactor 777 slats: plugin datarefs 1-sim/anim/slat* start at 0
        # (retracted).  Keyed translations carry the pivot placement and the
        # keyed rotations include large -90/-156 deg retraction keys at 0.
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        text += (
            "ANIM_begin\n"
            "ANIM_trans_begin 1-sim/anim/slatInnerR\n"
            "ANIM_trans_key 0 0.018 0.494 1.461\n"
            "ANIM_trans_key 0.5 0.5 0.2 1.2\n"
            "ANIM_trans_key 1 1.0 0.0 0.9\n"
            "ANIM_trans_end\n"
            "ANIM_rotate_begin 0.80643 0.11968 0.57909 1-sim/anim/slatInnerR\n"
            "ANIM_rotate_key 0 -90\nANIM_rotate_key 1 0\nANIM_rotate_end\n"
            "TRIS 0 3\nANIM_end\n"
        )
        with TempObj(text) as path:
            rest = parse_xplane_obj(path)
        self.assertEqual(rest.evaluated_keyframe_blocks, 2)
        # Rest pose = T(0.018, 0.494, 1.461) @ R(axis, -90) applied to
        # (0, 10, 0); an unrotated slat would land at Blender
        # (0.018, -1.461, 10.494), the -90 deg key must move it away.
        m = mat_mul(
            mat_translation(0.018, 0.494, 1.461),
            mat_rotation((0.80643, 0.11968, 0.57909), -90.0),
        )
        x = m[0] * 0.0 + m[1] * 10.0 + m[3]
        y = m[4] * 0.0 + m[5] * 10.0 + m[7]
        z = m[8] * 0.0 + m[9] * 10.0 + m[11]
        expected = (x, -z, y)
        c = tri_corners(rest)[0]
        self.assertAlmostEqual(c[0], expected[0], places=4)
        self.assertAlmostEqual(c[1], expected[1], places=4)
        self.assertAlmostEqual(c[2], expected[2], places=4)
        self.assertGreater(abs(c[1] - (-1.461)), 1.0)
        with TempObj(text) as path:
            at1 = parse_xplane_obj(path, animation_value=1.0)
        # At 1 (deployed) the rotation key is 0 deg: pure translation.
        c = tri_corners(at1)[0]
        self.assertAlmostEqual(c[0], 1.0, places=5)
        self.assertAlmostEqual(c[1], -0.9, places=5)
        self.assertAlmostEqual(c[2], 10.0, places=5)

    def test_gear_ground_rest_pose_opens_doors_and_compresses_oleo(self):
        # Third-party gear datarefs: door -> 1 (open while gear is down),
        # deflection -> middle of the keyed travel (weight on wheels).
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        door_text = text + (
            "ANIM_begin\n"
            "ANIM_rotate_begin 1 0 0 KA350/3d_anim/gear_1_door\n"
            "ANIM_rotate_key 1 45\nANIM_rotate_key 0 0\n"
            "ANIM_rotate_end\nTRIS 0 3\nANIM_end\n"
        )
        # (0,10,1) rotated +45 deg about XP X -> (0, 6.364, 7.778) XP
        # -> Blender (0, -7.778, 6.364).
        with TempObj(door_text) as path:
            door = parse_xplane_obj(path)
        corners = self._rounded_corners(door)
        self.assertEqual(corners, {(0.0, -7.071, 7.071), (0.0, -7.778, 6.364), (1.0, -7.071, 7.071)})
        self.assertEqual(door.ground_keyframe_blocks, 1)
        self.assertEqual(door.evaluated_keyframe_blocks, 1)

        def_text = text + (
            "ANIM_begin\n"
            "ANIM_trans_begin KA350/3d_anim/gear_1_def\n"
            "ANIM_trans_key 0 0 0 0\nANIM_trans_key 0.11 0 0 -0.33\n"
            "ANIM_trans_end\nTRIS 0 3\nANIM_end\n"
        )
        # Half travel at dataref 0.055: z -0.165 XP -> Blender y +0.165.
        with TempObj(def_text) as path:
            oleo = parse_xplane_obj(path)
        corners = self._rounded_corners(oleo)
        self.assertEqual(corners, {(0.0, 0.165, 10.0), (0.0, -0.835, 10.0), (1.0, 0.165, 10.0)})
        self.assertEqual(oleo.ground_keyframe_blocks, 1)
        # An explicit animation_value disables the ground-rest defaults.
        with TempObj(door_text) as path:
            door_at0 = parse_xplane_obj(path, animation_value=0.0)
        self.assertEqual(door_at0.ground_keyframe_blocks, 0)
        self.assertEqual(tri_corners(door_at0)[0], (0.0, 0.0, 10.0))
        with TempObj(def_text) as path:
            oleo_at0 = parse_xplane_obj(path, animation_value=0.0)
        self.assertEqual(oleo_at0.ground_keyframe_blocks, 0)
        self.assertEqual(
            self._rounded_corners(oleo_at0),
            {(0.0, 0.0, 10.0), (0.0, -1.0, 10.0), (1.0, 0.0, 10.0)},
        )

    def test_standard_xplane_gear_datarefs_pose_down(self):
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        text += (
            "ANIM_begin\n"
            "ANIM_rotate_begin 1 0 0 sim/flightmodel2/gear/deploy_ratio[1]\n"
            "ANIM_rotate_key 1 0\nANIM_rotate_key 0 60\n"
            "ANIM_rotate_end\n"
            "ANIM_rotate_begin 0 0 1 sim/flightmodel2/gear/tire_rotation_angle_deg[1]\n"
            "ANIM_rotate_key 0 0\nANIM_rotate_key 360 360\n"
            "ANIM_rotate_end\n"
            "TRIS 0 3\nANIM_end\n"
        )
        with TempObj(text) as path:
            parked = parse_xplane_obj(path)
        # deploy_ratio=1 and tire_rotation=0 both mean zero rotation delta.
        corners = self._rounded_corners(parked)
        self.assertEqual(corners, {(0.0, 0.0, 10.0), (0.0, -1.0, 10.0), (1.0, 0.0, 10.0)})
        self.assertEqual(parked.ground_keyframe_blocks, 2)
        # With explicit animation_value=0 the gear retracts (60 deg).
        with TempObj(text) as path:
            retracted = parse_xplane_obj(path, animation_value=0.0)
        self.assertNotIn((0.0, -1.0, 10.0), self._rounded_corners(retracted))
        self.assertEqual(retracted.ground_keyframe_blocks, 0)

    def test_legacy_short_trans_and_rotate_forms(self):
        # Four-token rotate means a constant angle.  File order is
        # M = T(1,0,0) @ Rz(+90).  make_single_triangle has file vertices
        # A=(0,0,0), C=(0,0,1), B=(0,1,0) -> Blender corners:
        # A=(1,0,0), B rotated to (-1,0,0)+T=(0,0,0) XP->(0,0,0),
        # C=(0,0,1)+T=(1,0,1) XP->(1,-1,0).
        text = make_single_triangle().replace(
            "TRIS 0 3\n",
            "ANIM_begin\nANIM_trans 1 0 0\nANIM_rotate 0 0 1 90\n"
            "TRIS 0 3\nANIM_end\n",
        )
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        rotated = {tuple(round(v, 5) for v in c) for c in tri_corners(parsed)}
        self.assertEqual(rotated, {(1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, -1.0, 0.0)})
        # Six-token range form: r1=0 at v1=0, r2=90 at v2=1 -> angle 0 at 0,
        # so only the translation applies.
        text = text.replace("ANIM_rotate 0 0 1 90\n", "ANIM_rotate 0 0 1 0 90\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        rotated = {tuple(round(v, 5) for v in c) for c in tri_corners(parsed)}
        self.assertEqual(rotated, {(1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (1.0, -1.0, 0.0)})

    def test_nested_transforms_compose_outer_times_inner(self):
        # Outer translate X+10, inner translate Y+1: local point (0,0,0) -> (10,1,0) XP.
        text = make_single_triangle()
        text = text.replace(
            "TRIS 0 3\n",
            "ANIM_begin\nANIM_trans 10 0 0 10 0 0 0 1 d\n"
            "ANIM_begin\nANIM_trans 0 1 0 0 1 0 0 1 d\nTRIS 0 3\nANIM_end\nANIM_end\n",
        )
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(tri_corners(parsed)[0], (10.0, 0.0, 1.0))

    def test_rotation_then_translation_inside_one_block(self):
        # In a single ANIM block the commands apply in file order: first the
        # rotation about the local origin, then the translation.
        # Point (0, 10, 0) rotated -90 about +Z -> (10, 0, 0), then +Z 5 -> (10, 0, 5).
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        text = text.replace(
            "IDX10 0 1 2\n",
            "IDX10 0 1 2\nANIM_begin\nANIM_rotate 0 0 1 -90 -90 0 1 d\nANIM_trans 0 0 5 0 0 5 0 1 d\nTRIS 0 3\nANIM_end\n",
        )
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        c0 = tri_corners(parsed)[0]
        self.assertAlmostEqual(c0[0], 10.0, places=5)
        self.assertAlmostEqual(c0[1], -5.0, places=5)
        self.assertAlmostEqual(c0[2], 0.0, places=5)

    def test_anim_hide_show_do_not_remove_geometry(self):
        text = make_single_triangle()
        text = text.replace(
            "TRIS 0 3\n",
            "ANIM_begin\nANIM_hide 0 1 sim/test\nANIM_trans 1 0 0 1 0 0 0 1 d\nTRIS 0 3\nANIM_end\n",
        )
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.emitted_triangles, 1)
        self.assertEqual(tri_corners(parsed)[0][0], 1.0)

    def test_unbalanced_anim_end_is_safe(self):
        text = make_single_triangle().replace("TRIS 0 3\n", "ANIM_end\nANIM_end\nTRIS 0 3\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.emitted_triangles, 1)

    def test_animation_commands_are_counted_as_ignored(self):
        text = make_single_triangle()
        text = text.replace("TRIS 0 3\n", "ANIM_begin\nANIM_trans 1 0 0 1 0 0 0 1 d\nTRIS 0 3\nANIM_end\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertNotIn("ANIM_begin", parsed.unknown_commands)
        self.assertNotIn("ANIM_trans", parsed.unknown_commands)


class AnimationRigTests(unittest.TestCase):
    """Beta animation tree (``collect_animations=True``)."""

    def _one_tri_obj(self, anim_body: str, after: str = ""):
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        return text + anim_body + after

    def test_keyed_rotation_builds_tree_with_raw_local_geometry(self):
        body = (
            "ANIM_begin\n"
            "ANIM_trans 0 0 5 0 0 5\n"
            "ANIM_rotate_begin 0 0 1 d/test/rot\n"
            "ANIM_rotate_key 0 0\n"
            "ANIM_rotate_key 2 90\n"
            "ANIM_rotate_end\n"
            "TRIS 0 3\n"
        )
        with TempObj(self._one_tri_obj(body, "ANIM_end\n")) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertTrue(parsed.collect_animations)
        self.assertEqual([n.kind for n in parsed.anim_nodes], ["root", "static", "keyed_rot"])
        self.assertEqual([n.parent for n in parsed.anim_nodes], [None, 0, 1])
        rot = parsed.anim_nodes[2]
        self.assertEqual(rot.dataref, "d/test/rot")
        self.assertEqual(rot.axis, (0.0, 0.0, 1.0))
        self.assertEqual(rot.keys, [(0.0, (0.0,)), (2.0, (90.0,))])
        self.assertEqual(rot.rest_dataref_value, 0.0)
        self.assertEqual(rot.rest_scalar, 0.0)
        self.assertEqual(list(parsed.anim_tri_nodes), [2])
        # Geometry is raw/local: only X-Plane -> Blender axes, no transforms.
        corners = tri_corners(parsed)
        self.assertEqual(corners[0], (0.0, 0.0, 10.0))
        self.assertEqual(corners[1], (1.0, 0.0, 10.0))
        self.assertEqual(corners[2], (0.0, -1.0, 10.0))
        # The default (non-rig) parse still flattens the rest pose.
        with TempObj(self._one_tri_obj(body, "ANIM_end\n")) as path:
            plain = parse_xplane_obj(path)
        self.assertEqual(len(plain.anim_nodes), 0)
        self.assertEqual(len(plain.anim_tri_nodes), 0)
        self.assertFalse(plain.collect_animations)
        self.assertNotEqual(tri_corners(plain)[0], corners[0])
        # A rig parse is independent of the static-pose options: disabling
        # the static pose still collects the animation tree and raw geometry.
        with TempObj(self._one_tri_obj(body, "ANIM_end\n")) as path:
            raw = parse_xplane_obj(
                path, collect_animations=True, apply_animation_pose=False,
                animation_value=2.0)
        self.assertEqual([n.kind for n in raw.anim_nodes], ["root", "static", "keyed_rot"])
        self.assertEqual(raw.anim_nodes[2].rest_dataref_value, 0.0)
        self.assertEqual(raw.anim_nodes[2].rest_scalar, 0.0)
        self.assertEqual(raw.anim_nodes[2].keys, [(0.0, (0.0,)), (2.0, (90.0,))])
        self.assertEqual(list(raw.anim_tri_nodes), [2])
        self.assertEqual(tri_corners(raw)[0], corners[0])
        # Without the rig request the static pose options still apply, so the
        # flattening value is different.
        with TempObj(self._one_tri_obj(body, "ANIM_end\n")) as path:
            flat = parse_xplane_obj(path, animation_value=2.0)
        self.assertEqual(len(flat.anim_nodes), 0)
        self.assertNotEqual(tri_corners(flat)[0], corners[0])

    def test_nested_scopes_parent_geometry_and_pop_correctly(self):
        body = (
            "ANIM_begin\n"
            "ANIM_trans 1 0 0 1 0 0\n"
            "ANIM_begin\n"
            "ANIM_rotate_begin 0 0 1 d/A\nANIM_rotate_key 0 0\nANIM_rotate_key 1 15\nANIM_rotate_end\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
            "ANIM_begin\n"
            "ANIM_rotate_begin 0 1 0 d/B\nANIM_rotate_key 0 0\nANIM_rotate_key 1 30\nANIM_rotate_end\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        kinds = [n.kind for n in parsed.anim_nodes]
        self.assertEqual(kinds, ["root", "static", "keyed_rot", "keyed_rot"])
        self.assertEqual([n.parent for n in parsed.anim_nodes], [None, 0, 1, 0])
        self.assertEqual(parsed.anim_nodes[2].dataref, "d/A")
        self.assertEqual(parsed.anim_nodes[3].dataref, "d/B")
        self.assertEqual(parsed.anim_nodes[3].axis, (0.0, 1.0, 0.0))
        # First triangle inside nested block A, second after ANIM_end under the
        # static translation, third under the root-level B block.
        self.assertEqual(list(parsed.anim_tri_nodes), [2, 1, 3])
        self.assertEqual(len(parsed.face_materials), 3)

    def test_keyed_translation_rest_pose_and_keys(self):
        body = (
            "ANIM_begin\n"
            "ANIM_trans_begin d/test/tr\n"
            "ANIM_trans_key 0 0 0 0\n"
            "ANIM_trans_key 2 4 0 1\n"
            "ANIM_trans_end\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual([n.kind for n in parsed.anim_nodes], ["root", "keyed_trans"])
        node = parsed.anim_nodes[1]
        self.assertEqual(node.parent, 0)
        self.assertEqual(node.dataref, "d/test/tr")
        self.assertEqual(node.keys, [(0.0, (0.0, 0.0, 0.0)), (2.0, (4.0, 0.0, 1.0))])
        self.assertEqual(node.rest_dataref_value, 0.0)
        self.assertEqual(node.rest_translation, (0.0, 0.0, 0.0))
        self.assertEqual(list(parsed.anim_tri_nodes), [1])

    def test_gear_keyed_block_keeps_ground_rest_in_rig(self):
        body = (
            "ANIM_begin\n"
            "ANIM_trans_begin sim/flightmodel2/gear/deploy_ratio[0]\n"
            "ANIM_trans_key 0 0 0 0\n"
            "ANIM_trans_key 1 0 -1 0\n"
            "ANIM_trans_end\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        node = parsed.anim_nodes[1]
        self.assertEqual(node.rest_dataref_value, 1.0)
        self.assertEqual(node.rest_translation, (0.0, -1.0, 0.0))
        self.assertEqual(parsed.ground_keyframe_blocks, 1)
        self.assertEqual(parsed.evaluated_keyframe_blocks, 1)

    def test_native_rest_in_rig_uses_dataref_zero(self):
        # 0.6.0: rig mode is native -- no gear ground-pose correction, so
        # the rig rest pose is the OBJ as written (dataref 0).  The static
        # (non-rig) parse keeps the parked pose; see test_gear_ground_rest_pose.
        body = (
            "ANIM_begin\n"
            "ANIM_trans_begin sim/flightmodel2/gear/deploy_ratio[0]\n"
            "ANIM_trans_key 0 0 0 0\n"
            "ANIM_trans_key 1 0 -1 0\n"
            "ANIM_trans_end\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True, native_rest=True)
        node = parsed.anim_nodes[1]
        self.assertEqual(node.rest_dataref_value, 0.0)
        self.assertEqual(node.rest_translation, (0.0, 0.0, 0.0))
        self.assertEqual(parsed.ground_keyframe_blocks, 0)
        self.assertEqual(parsed.evaluated_keyframe_blocks, 1)
        # The keys themselves are unchanged -- only the rest pose moved.
        self.assertEqual(node.keys, [(0.0, (0.0, 0.0, 0.0)), (1.0, (0.0, -1.0, 0.0))])

    def test_constant_keyed_block_folds_into_static_node(self):
        body = (
            "ANIM_begin\n"
            "ANIM_rotate_begin 0 0 1 d/test/const\n"
            "ANIM_rotate_key 0 30\n"
            "ANIM_rotate_key 1 30\n"
            "ANIM_rotate_end\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual([n.kind for n in parsed.anim_nodes], ["root", "static"])
        node = parsed.anim_nodes[1]
        self.assertEqual(node.dataref, "d/test/const")
        self.assertEqual(node.keys, [(0.0, (30.0,)), (1.0, (30.0,))])
        self.assertIsNotNone(node.static_matrix)
        # The matrix equals a constant 30 degree rotation about +Z.
        self.assertEqual(node.static_matrix, mat_rotation((0, 0, 1), 30.0))
        self.assertEqual(list(parsed.anim_tri_nodes), [1])
        self.assertEqual(parsed.anim_nodes[0].kind, "root")
        # Identity constant blocks create no node at all.
        zero_body = body.replace("30", "0")
        with TempObj(self._one_tri_obj(zero_body)) as path:
            zero = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual([n.kind for n in zero.anim_nodes], ["root"])
        self.assertEqual(list(zero.anim_tri_nodes), [0])

    def test_short_two_point_dataref_forms_become_keyed_nodes(self):
        body = (
            "ANIM_begin\n"
            "ANIM_trans 1 0 0 2 0 0 0 1 d/test/tr\n"
            "ANIM_rotate 0 0 1 0 90 0 1 d/test/rot\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(
            [n.kind for n in parsed.anim_nodes],
            ["root", "keyed_trans", "keyed_rot"],
        )
        tr, rot = parsed.anim_nodes[1], parsed.anim_nodes[2]
        self.assertEqual(tr.parent, 0)
        self.assertEqual(tr.keys, [(0.0, (1.0, 0.0, 0.0)), (1.0, (2.0, 0.0, 0.0))])
        self.assertEqual(tr.rest_translation, (1.0, 0.0, 0.0))
        self.assertEqual(rot.parent, 1)
        self.assertEqual(rot.keys, [(0.0, (0.0,)), (1.0, (90.0,))])
        self.assertEqual(rot.rest_scalar, 0.0)
        self.assertEqual(list(parsed.anim_tri_nodes), [2])
        self.assertEqual(parsed.keyframe_blocks, 2)
        self.assertEqual(parsed.evaluated_keyframe_blocks, 2)
        # Without a dataref the short form stays a static placement node.
        static_body = body.replace(
            "ANIM_trans 1 0 0 2 0 0 0 1 d/test/tr",
            "ANIM_trans 1 0 0 1 0 0 0 1",
        ).replace(
            "ANIM_rotate 0 0 1 0 90 0 1 d/test/rot",
            "ANIM_rotate 0 0 1 30 30 0 1",
        )
        with TempObj(self._one_tri_obj(static_body)) as path:
            static = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual([n.kind for n in static.anim_nodes], ["root", "static", "static"])
        for node in static.anim_nodes[1:]:
            self.assertEqual(node.keys, [])
        self.assertEqual(list(static.anim_tri_nodes), [2])

    def test_lod_switch_resets_animation_tip_and_keeps_secondary_lod(self):
        body = (
            "ANIM_begin\nANIM_trans 2 0 0 2 0 0\n"
            "ANIM_rotate_begin 0 0 1 d/a\nANIM_rotate_key 0 0\nANIM_rotate_key 1 10\nANIM_rotate_end\n"
            "TRIS 0 3\nANIM_end\n"
            "ATTR_LOD 0 400\n"
            "ATTR_LOD 400 1000\n"
            "ANIM_begin\nANIM_trans 9 0 0 9 0 0\n"
            "ANIM_rotate_begin 0 0 1 d/b\nANIM_rotate_key 0 0\nANIM_rotate_key 1 10\nANIM_rotate_end\n"
            "TRIS 0 3\nANIM_end\n"
        )
        with TempObj(HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n" + body) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        # 0.12.0 (B1): each LOD builds its own node tree (the
        # reset starts a fresh tree), so the second LOD has its own
        # static + keyed_rot nodes, tagged lod 1.
        self.assertEqual([n.kind for n in parsed.anim_nodes],
                         ["root", "static", "keyed_rot", "static", "keyed_rot"])
        self.assertEqual(parsed.anim_nodes[2].dataref, "d/a")
        self.assertEqual(parsed.anim_nodes[4].dataref, "d/b")
        self.assertEqual([n.lod for n in parsed.anim_nodes], [0, 0, 0, 1, 1])
        self.assertEqual(list(parsed.anim_tri_nodes), [2, 4])
        self.assertEqual(list(parsed.lod_tri), [0, 1])
        self.assertEqual(parsed.keyframe_blocks, 2)
        self.assertEqual(parsed.skipped_lod_triangles, 0)

    def test_rig_collection_is_independent_of_static_pose_options(self):
        body = (
            "ANIM_begin\nANIM_rotate_begin 0 0 1 d\nANIM_rotate_key 0 30\n"
            "ANIM_rotate_key 1 90\nANIM_rotate_end\nTRIS 0 3\nANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            combos = [
                dict(collect_animations=True),
                dict(collect_animations=True, apply_animation_pose=False),
                dict(collect_animations=True, animation_value=1.0),
                dict(collect_animations=True, apply_animation_pose=False,
                     animation_value=0.25),
            ]
            results = [parse_xplane_obj(path, **kwargs) for kwargs in combos]
            flat = parse_xplane_obj(path)
            plain = parse_xplane_obj(path, apply_animation_pose=False)
        for parsed in results:
            self.assertTrue(parsed.collect_animations)
            self.assertEqual([n.kind for n in parsed.anim_nodes], ["root", "keyed_rot"])
            self.assertEqual(parsed.anim_nodes[1].keys, [(0.0, (30.0,)), (1.0, (90.0,))])
            self.assertEqual(parsed.anim_nodes[1].rest_scalar, 30.0)
            self.assertEqual(list(parsed.anim_tri_nodes), [1])
            self.assertEqual(parsed.evaluated_keyframe_blocks, 1)
            self.assertEqual(parsed.positions, results[0].positions)
        # Non-rig parses stay flat: the default static pose is rotated by the
        # rest keys (30 deg), the disabled pose leaves the raw vertices.
        for non_rig in (flat, plain):
            self.assertFalse(non_rig.collect_animations)
            self.assertEqual(len(non_rig.anim_nodes), 0)
            self.assertEqual(len(non_rig.anim_tri_nodes), 0)
        self.assertEqual(flat.evaluated_keyframe_blocks, 1)
        self.assertEqual(plain.evaluated_keyframe_blocks, 0)
        self.assertNotEqual(flat.positions, results[0].positions)
        self.assertEqual(plain.positions, results[0].positions)

    def test_single_line_gear_dataref_uses_ground_rest(self):
        body = (
            "ANIM_begin\n"
            "ANIM_rotate 0 0 1 82 0 0 1 sim/flightmodel2/gear/deploy_ratio[1]\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            rest = parse_xplane_obj(path)
            at0 = parse_xplane_obj(path, animation_value=0.0)
            rig = parse_xplane_obj(path, collect_animations=True,
                                   apply_animation_pose=False)
        node = rig.anim_nodes[1]
        self.assertEqual(node.kind, "keyed_rot")
        self.assertEqual(node.rest_dataref_value, 1.0)
        self.assertEqual(node.rest_scalar, 0.0)
        # Gear down (dataref 1 -> 0 deg) is the default pose; dataref 0 is the
        # retracted key (82 deg).  Static default and rig frame 0 agree.
        self.assertEqual(rest.positions, rig.positions)
        self.assertEqual(tri_corners(rest)[0], (0.0, 0.0, 10.0))
        self.assertNotEqual(tri_corners(at0)[0], (0.0, 0.0, 10.0))

    def test_rig_normals_are_raw_local_not_rest_rotated(self):
        # Vertex normals +X in X-Plane -> +X in Blender; the 90 degree rest
        # rotation about +Z must live in the node, not in the stored normals.
        text = HEADER + vt(0, 0, 0, 1, 0, 0) + vt(0, 0, 1, 1, 0, 0) + vt(0, 1, 0, 1, 0, 0) + "IDX10 0 1 2\n"
        text += (
            "ANIM_begin\nANIM_rotate_begin 0 0 1 d\nANIM_rotate_key 0 90\nANIM_rotate_key 1 90\n"
            "ANIM_rotate_end\nTRIS 0 3\nANIM_end\n"
        )
        # Make the block non-constant so it stays keyed (keys 0->90, 1->90 are constant).
        text = text.replace("ANIM_rotate_key 1 90", "ANIM_rotate_key 1 180")
        with TempObj(text) as path:
            rig = parse_xplane_obj(path, collect_animations=True)
            plain = parse_xplane_obj(path)
        for n in tri_normals(rig):
            self.assertAlmostEqual(n[0], 1.0, places=6)
            self.assertAlmostEqual(n[1], 0.0, places=6)
            self.assertAlmostEqual(n[2], 0.0, places=6)
        # Static parse rotates the normals by the 90 degree rest pose
        # (+X in X-Plane -> +Y in X-Plane -> +Z in Blender).
        n0 = tri_normals(plain)[0]
        self.assertAlmostEqual(n0[0], 0.0, places=5)
        self.assertAlmostEqual(n0[1], 0.0, places=5)
        self.assertAlmostEqual(n0[2], 1.0, places=5)


class MatrixHelperTests(unittest.TestCase):
    def test_rotation_matches_known_axes(self):
        r = mat_rotation((0, 0, 1), 90)
        # (1,0,0) -> (0,1,0)
        self.assertAlmostEqual(r[0], 0.0)
        self.assertAlmostEqual(r[1], -1.0)
        self.assertAlmostEqual(r[4], 1.0)
        self.assertAlmostEqual(r[5], 0.0)

    def test_identity_and_mul(self):
        t = mat_translation(1, 2, 3)
        self.assertEqual(mat_mul(IDENTITY, t), t)
        self.assertEqual(mat_mul(t, IDENTITY), t)
        m = mat_mul(t, t)
        self.assertEqual((m[3], m[7], m[11]), (2.0, 4.0, 6.0))

    def test_blender_face_normal_matches_rotated_vertex_normal(self):
        # A rotation with a non-zero angle: both vertex normals and positions
        # are transformed by the same matrix, so they must stay aligned.
        text = make_single_triangle(normal=(1.0, 0.0, 0.0))
        text = text.replace("TRIS 0 3\n", "ANIM_begin\nANIM_rotate 0 1 0 30 30 0 1 d\nTRIS 0 3\nANIM_end\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        c = tri_corners(parsed)
        e1 = [c[1][i] - c[0][i] for i in range(3)]
        e2 = [c[2][i] - c[0][i] for i in range(3)]
        gn = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]]
        ln = math.sqrt(sum(v * v for v in gn))
        gn = [v / ln for v in gn]
        for n in tri_normals(parsed):
            for i in range(3):
                self.assertAlmostEqual(gn[i], n[i], places=5)


class VisibilityTests(unittest.TestCase):
    """ANIM_hide / ANIM_show (0.7.0): visibility nodes in rig mode."""

    def _one_tri_obj(self, anim_body: str, after: str = ""):
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        return text + anim_body + after

    def test_hide_and_show_share_one_visibility_node(self):
        body = (
            "ANIM_begin\n"
            "ANIM_hide 0 0\n"
            "ANIM_show 1 1 sim/cockpit/warnings/test\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual([n.kind for n in parsed.anim_nodes], ["root", "visibility"])
        node = parsed.anim_nodes[1]
        self.assertEqual(node.parent, 0)
        self.assertEqual(
            [(r.kind, r.v1, r.v2, r.dataref) for r in node.visibility],
            [("hide", 0.0, 0.0, ""), ("show", 1.0, 1.0, "sim/cockpit/warnings/test")],
        )
        self.assertEqual(list(parsed.anim_tri_nodes), [1])
        self.assertEqual(parsed.visibility_lines, 2)
        self.assertEqual(parsed.emitted_triangles, 1)

    def test_hide_without_dataref_keeps_empty_dataref(self):
        # Laminar's cockpit_panel.obj writes "ANIM_hide 0 0 #hide_ever".
        body = "ANIM_begin\nANIM_hide 0.000000 0.000000 #hide_ever\nTRIS 0 3\nANIM_end\n"
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        rule = parsed.anim_nodes[1].visibility[0]
        self.assertEqual((rule.kind, rule.v1, rule.v2, rule.dataref), ("hide", 0.0, 0.0, ""))

    def test_show_after_keyed_node_becomes_child_of_it(self):
        body = (
            "ANIM_begin\n"
            "ANIM_rotate_begin 0 0 1 d/test/rot\n"
            "ANIM_rotate_key 0 0\n"
            "ANIM_rotate_key 1 90\n"
            "ANIM_rotate_end\n"
            "ANIM_show 0 1 d/test/vis\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(
            [n.kind for n in parsed.anim_nodes], ["root", "keyed_rot", "visibility"])
        self.assertEqual(parsed.anim_nodes[2].parent, 1)
        self.assertEqual(list(parsed.anim_tri_nodes), [2])

    def test_nested_visibility_blocks_nest(self):
        body = (
            "ANIM_begin\n"
            "ANIM_hide 0 0\n"
            "ANIM_begin\n"
            "ANIM_show 2 2 d/test/inner\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(
            [n.kind for n in parsed.anim_nodes], ["root", "visibility", "visibility"])
        self.assertEqual(parsed.anim_nodes[2].parent, 1)
        self.assertEqual(list(parsed.anim_tri_nodes), [2])

    def test_static_mode_counts_but_creates_no_visibility_node(self):
        body = "ANIM_begin\nANIM_hide 0 0\nANIM_show 1 1 d/test\nTRIS 0 3\nANIM_end\n"
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.visibility_lines, 2)
        self.assertEqual(len(parsed.anim_nodes), 0)
        self.assertEqual(parsed.emitted_triangles, 1)


class KeyframeLoopTests(unittest.TestCase):
    """ANIM_keyframe_loop attribution (0.7.0)."""

    def _one_tri_obj(self, anim_body: str, after: str = ""):
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        return text + anim_body + after

    def test_loop_inside_trans_block(self):
        body = (
            "ANIM_begin\n"
            "ANIM_trans_begin d/test/tr\n"
            "ANIM_trans_key 0 0 0 0\n"
            "ANIM_trans_key 1 1 0 0\n"
            "ANIM_keyframe_loop 3\n"
            "ANIM_trans_end\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(parsed.anim_nodes[1].loop, 3.0)
        self.assertEqual(parsed.loop_lines, 1)
        self.assertEqual(parsed.loop_lines_unattached, 0)

    def test_loop_inside_rot_block(self):
        body = (
            "ANIM_begin\n"
            "ANIM_rotate_begin 0 0 1 d/test/rot\n"
            "ANIM_rotate_key 0 0\n"
            "ANIM_rotate_key 1 360\n"
            "ANIM_keyframe_loop 1\n"
            "ANIM_rotate_end\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(parsed.anim_nodes[1].loop, 1.0)

    def test_loop_after_hide_attaches_to_rule(self):
        body = (
            "ANIM_begin\n"
            "ANIM_hide 0 1 d/test/vis\n"
            "ANIM_keyframe_loop 2\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(parsed.anim_nodes[1].visibility[0].loop, 2.0)

    def test_loop_after_range_form_attaches_to_keyed_node(self):
        body = (
            "ANIM_begin\n"
            "ANIM_trans 0 0 0 1 0 0 0 1 d/test/tr\n"
            "ANIM_keyframe_loop 2\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(parsed.anim_nodes[1].kind, "keyed_trans")
        self.assertEqual(parsed.anim_nodes[1].loop, 2.0)

    def test_loop_with_no_target_is_counted_and_warned(self):
        body = "ANIM_keyframe_loop 2\nTRIS 0 3\n"
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(parsed.loop_lines, 1)
        self.assertEqual(parsed.loop_lines_unattached, 1)
        self.assertTrue(any("ANIM_keyframe_loop" in w for w in parsed.warnings))

    def test_loop_on_constant_block_has_no_effect(self):
        body = (
            "ANIM_begin\n"
            "ANIM_rotate_begin 0 0 1 d/test/rot\n"
            "ANIM_rotate_key 0 30\n"
            "ANIM_rotate_key 1 30\n"
            "ANIM_keyframe_loop 2\n"
            "ANIM_rotate_end\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
        )
        with TempObj(self._one_tri_obj(body)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(parsed.anim_nodes[1].kind, "static")
        self.assertEqual(parsed.anim_nodes[1].loop, 0.0)
        self.assertTrue(any("ANIM_keyframe_loop" in w for w in parsed.warnings))


class ManipulatorTests(unittest.TestCase):
    """ATTR_manip_* parsing (0.7.0)."""

    def _obj_with_lines(self, lines: str, tris: int = 1):
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        text += lines
        text += "TRIS 0 3\n" * tris
        return text

    def test_all_typed_manipulator_types_parse(self):
        lines = (
            "ATTR_manip_drag_xy four_arrows 0 1 0 1 0 1 d/one d/two Tip XY\n"
            "TRIS 0 3\n"
            "ATTR_manip_drag_axis hand 0 0 1 0 1 d/axis Tip axis\n"
            "TRIS 0 3\n"
            "ATTR_manip_drag_axis_pix hand 0 1 1 0 1 d/pix Tip pix\n"
            "TRIS 0 3\n"
            "ATTR_manip_command hand sim/test/cmd Press me\n"
            "TRIS 0 3\n"
            "ATTR_manip_command_axis hand 0 0 1 sim/test/up sim/test/down Axis cmd\n"
            "TRIS 0 3\n"
            "ATTR_manip_command_knob hand sim/test/up sim/test/down Knob\n"
            "TRIS 0 3\n"
            "ATTR_manip_command_knob2 hand sim/test/cmd Knob2\n"
            "TRIS 0 3\n"
            "ATTR_manip_command_switch_up_down hand sim/test/up sim/test/down Sw UD\n"
            "TRIS 0 3\n"
            "ATTR_manip_command_switch_left_right hand sim/test/l sim/test/r Sw LR\n"
            "TRIS 0 3\n"
            "ATTR_manip_push hand 1 0 d/push Push it\n"
            "TRIS 0 3\n"
            "ATTR_manip_radio hand 1 d/radio Radio\n"
            "TRIS 0 3\n"
            "ATTR_manip_delta hand 1 0 0 1 d/delta Delta\n"
            "TRIS 0 3\n"
            "ATTR_manip_wrap hand 1 0 0 1 d/wrap Wrap\n"
            "TRIS 0 3\n"
            "ATTR_manip_toggle hand 1 0 d/toggle Toggle\n"
            "TRIS 0 3\n"
            "ATTR_manip_axis_knob hand 0 1 0.1 0.5 d/aknob Axis knob\n"
            "TRIS 0 3\n"
            "ATTR_manip_axis_switch_up_down hand 0 1 0.1 0.5 d/asw Axis sw\n"
            "TRIS 0 3\n"
            "ATTR_manip_axis_switch_left_right hand 0 1 0.1 0.5 d/asw2 Axis sw2\n"
            "TRIS 0 3\n"
            "ATTR_manip_noop\n"
            "TRIS 0 3\n"
            "ATTR_manip_drag_rotate hand 0 0 0 0 0 1 0 90 0 0 1 d/rot1 d/rot2 Rotate\n"
            "TRIS 0 3\n"
        )
        with TempObj(self._obj_with_lines(lines, tris=0)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        types = [m.type for m in parsed.manipulators]
        self.assertEqual(types, [
            "drag_xy", "drag_axis", "drag_axis_pix", "command", "command_axis",
            "command_knob", "command_knob2", "command_switch_up_down",
            "command_switch_left_right", "push", "radio", "delta", "wrap",
            "toggle", "axis_knob", "axis_switch_up_down",
            "axis_switch_left_right", "noop", "drag_rotate",
        ])
        self.assertTrue(all(not m.verbatim for m in parsed.manipulators))
        self.assertEqual(list(parsed.manip_tri), list(range(19)))
        self.assertTrue(parsed.is_cockpit)
        drag_xy = parsed.manipulators[0]
        self.assertEqual(drag_xy.params[0], "four_arrows")
        self.assertEqual(drag_xy.params[7], "d/one")
        self.assertEqual(drag_xy.params[8], "d/two")
        # The tooltip is the trailing words, kept as separate tokens.
        self.assertEqual(" ".join(str(t) for t in drag_xy.params[9:]), "Tip XY")
        command = parsed.manipulators[3]
        self.assertEqual(command.params[:2], ("hand", "sim/test/cmd"))
        self.assertEqual(" ".join(str(t) for t in command.params[2:]), "Press me")
        self.assertEqual(parsed.manipulators[18].params[0], "hand")

    def test_manip_none_clears_active_manipulator(self):
        lines = "ATTR_manip_command hand sim/test/cmd Go\nTRIS 0 3\nATTR_manip_none\nTRIS 0 3\n"
        with TempObj(self._obj_with_lines(lines, tris=0)) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.manipulators), 1)
        self.assertEqual(list(parsed.manip_tri), [0, -1])

    def test_detent_ranges_attach_after_and_before_the_manip_line(self):
        # Companion lines are state, not records: they belong to the
        # manipulator in effect at the next TRIS.  Ranges written before a
        # manip line (the OBJ8 spec order, and the C90B pattern) are
        # consumed by that line; ranges written after it but before its
        # TRIS (the order XPlane2Blender writes) attach to it at the TRIS.
        # A range written after a TRIS therefore belongs to the NEXT
        # manipulator, not to the previous one — the previous manipulator's
        # geometry is already emitted.
        lines = (
            # Ranges written before any manipulator belong to the next one.
            "ATTR_axis_detent_range 0.1 0.3 0.02\n"
            "ATTR_manip_drag_axis hand 0 0 1 0 1 d/axis Lever\n"
            "ATTR_axis_detented 0 0 1 0 1 d/axis\n"
            "ATTR_axis_detent_range 0 0.2 0.01\n"
            "ATTR_axis_detent_range 0.8 1 0.01\n"
            "TRIS 0 3\n"
            # A range after the first manipulator's TRIS belongs to the
            # next manipulator.
            "ATTR_axis_detent_range 0.4 0.6 0.03\n"
            "ATTR_manip_drag_axis hand 0 1 0 0 1 d/axis2 Lever2\n"
            "TRIS 0 3\n"
        )
        with TempObj(self._obj_with_lines(lines, tris=0)) as path:
            parsed = parse_xplane_obj(path)
        first, second = parsed.manipulators
        self.assertTrue(first.detented)
        self.assertEqual(first.detent_axis, (0.0, 0.0, 1.0, 0.0, 1.0, "d/axis"))
        self.assertEqual(first.detent_ranges, [
            (0.1, 0.3, 0.02), (0.0, 0.2, 0.01), (0.8, 1.0, 0.01)])
        self.assertEqual(second.detent_ranges, [(0.4, 0.6, 0.03)])

    def test_detent_companions_before_manip_line_do_not_leak_to_previous(self):
        # Regression: companions written before a manip line (spec order)
        # while an earlier manipulator is still active belong to the new
        # manipulator, not to the earlier one.
        lines = (
            "ATTR_manip_command hand sim/test/cmd Go\n"
            "TRIS 0 3\n"
            "ATTR_axis_detented 0 0 0.02 0 1 d/detent\n"
            "ATTR_axis_detent_range 0.0 0.5 0.01\n"
            "ATTR_manip_drag_axis hand 0.1 0 0 0 1 d/axis Lever\n"
            "TRIS 0 3\n"
        )
        with TempObj(self._obj_with_lines(lines, tris=0)) as path:
            parsed = parse_xplane_obj(path)
        command, drag = parsed.manipulators
        self.assertFalse(command.detented)
        self.assertEqual(command.detent_ranges, [])
        self.assertTrue(drag.detented)
        self.assertEqual(drag.detent_axis, (0.0, 0.0, 0.02, 0.0, 1.0, "d/detent"))
        self.assertEqual(drag.detent_ranges, [(0.0, 0.5, 0.01)])

    def test_detent_companions_after_manip_line_attach_at_tris(self):
        # The order XPlane2Blender writes: manip line first, companions
        # after it, TRIS last — they still belong to that manipulator.
        lines = (
            "ATTR_manip_drag_axis hand 0.1 0 0 0 1 d/axis Lever\n"
            "ATTR_axis_detented 0 0 0.02 0 1 d/detent\n"
            "ATTR_axis_detent_range 0.0 0.5 0.01\n"
            "TRIS 0 3\n"
        )
        with TempObj(self._obj_with_lines(lines, tris=0)) as path:
            parsed = parse_xplane_obj(path)
        (drag,) = parsed.manipulators
        self.assertTrue(drag.detented)
        self.assertEqual(drag.detent_axis, (0.0, 0.0, 0.02, 0.0, 1.0, "d/detent"))
        self.assertEqual(drag.detent_ranges, [(0.0, 0.5, 0.01)])

    def test_manip_wheel_and_keyframe_attach(self):
        lines = (
            "ATTR_manip_drag_rotate hand 0 0 0 0 0 1 0 90 0 0 1 d/r1 d/r2 Knob\n"
            "ATTR_manip_keyframe 0 0\n"
            "ATTR_manip_keyframe 0.5 45\n"
            "ATTR_manip_keyframe 1 90\n"
            "ATTR_manip_wheel 0.25\n"
            "TRIS 0 3\n"
        )
        with TempObj(self._obj_with_lines(lines, tris=0)) as path:
            parsed = parse_xplane_obj(path)
        manip = parsed.manipulators[0]
        self.assertEqual(manip.keyframes, [(0.0, 0.0), (0.5, 45.0), (1.0, 90.0)])
        self.assertEqual(manip.wheel_delta, 0.25)

    def test_manip_device_is_verbatim(self):
        lines = "ATTR_manip_device some_plugin 1 2 3\nTRIS 0 3\n"
        with TempObj(self._obj_with_lines(lines, tris=0)) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.manipulators[0].type, "device")
        self.assertTrue(parsed.manipulators[0].verbatim)

    def test_unknown_manip_type_is_verbatim_not_unknown_command(self):
        lines = "ATTR_manip_future hand 1 2 3\nTRIS 0 3\n"
        with TempObj(self._obj_with_lines(lines, tris=0)) as path:
            parsed = parse_xplane_obj(path)
        self.assertTrue(parsed.manipulators[0].verbatim)
        self.assertNotIn("ATTR_manip_future", parsed.unknown_commands)

    def test_manip_raw_lines_keep_file_order(self):
        # Companion lines before and after the manipulator line are kept
        # in file order, so the verbatim carry can write them back.
        lines = (
            "ATTR_axis_detent_range 0.0 0.5 0.1\n"
            "ATTR_manip_drag_axis hand 0 0 1 0 1\n"
            "ATTR_axis_detent_range 0.5 1.0 0.1\n"
            "TRIS 0 3\n"
        )
        with TempObj(self._obj_with_lines(lines, tris=0)) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.manipulators[0].raw_lines, [
            "ATTR_axis_detent_range 0.0 0.5 0.1",
            "ATTR_manip_drag_axis hand 0 0 1 0 1",
            "ATTR_axis_detent_range 0.5 1.0 0.1",
        ])

    def test_cockpit_detection(self):
        with TempObj(self._obj_with_lines("TRIS 0 3\n", tris=0)) as path:
            plain = parse_xplane_obj(path)
        self.assertFalse(plain.is_cockpit)
        with TempObj(self._obj_with_lines("ATTR_cockpit\nTRIS 0 3\n", tris=0)) as path:
            cockpit = parse_xplane_obj(path)
        self.assertTrue(cockpit.is_cockpit)


class LightTests(unittest.TestCase):
    """LIGHT_* and ATTR_light_level parsing (0.7.0)."""

    def _obj_with_lines(self, lines: str):
        text = HEADER + vt(0, 10, 0) + vt(0, 10, 1) + vt(1, 10, 0) + "IDX10 0 1 2\n"
        return text + lines + "TRIS 0 3\n"

    def test_light_param_parsed_verbatim(self):
        lines = "LIGHT_PARAM airplane_nav_left_size -5.39 0.78 0.85 0.50 -0.40\n"
        with TempObj(self._obj_with_lines(lines)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(len(parsed.lights), 1)
        light = parsed.lights[0]
        self.assertEqual(light.kind, "param")
        self.assertEqual(light.name, "airplane_nav_left_size")
        self.assertEqual(light.position, (-5.39, 0.78, 0.85))
        self.assertEqual(light.params, "0.50 -0.40")
        # 0.14.1 (Fix A): a plain intensity carries no "cd" suffix.
        self.assertFalse(light.photometric_cd)
        # World position: X-Plane (x, y, z) -> Blender (x, -z, y).
        self.assertEqual(light.world_position_blender, (-5.39, -0.85, 0.78))
        self.assertEqual(light.node, 0)
        self.assertEqual(parsed.light_lines, 1)

    def test_light_named_and_custom_parsed(self):
        lines = (
            "LIGHT_NAMED airplane_beacon 0 1 2\n"
            "LIGHT_CUSTOM 1 2 3 1 0 0 5 0.5 0 0 1 1 sim/test/light\n"
            "LIGHT_SPILL_CUSTOM 1 2 3 1 0 0 1 0.5 0 0 1 0.9 sim/test/spill\n"
        )
        with TempObj(self._obj_with_lines(lines)) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual([l.kind for l in parsed.lights], ["named", "custom", "spill_custom"])
        self.assertEqual(parsed.lights[0].params, "")
        self.assertEqual(parsed.lights[0].name, "airplane_beacon")
        self.assertEqual(parsed.lights[1].params, "1 0 0 5 0.5 0 0 1 1 sim/test/light")
        self.assertEqual(parsed.lights[2].params, "1 0 0 1 0.5 0 0 1 0.9 sim/test/spill")

    def test_light_named_paramdef_name_parses_as_named(self):
        # 0.9.0: LIGHT_NAMED whose name has a LIGHT_PARAM_DEF
        # (airplane_nav_left_size is one) cancels the whole
        # XPlane2Blender export — the parser must still record it as a
        # named light so the importer can warn.
        lines = "LIGHT_NAMED airplane_nav_left_size -5.39 0.78 0.85\n"
        with TempObj(self._obj_with_lines(lines)) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.lights), 1)
        self.assertEqual(parsed.lights[0].kind, "named")
        self.assertEqual(parsed.lights[0].name, "airplane_nav_left_size")

    def test_light_param_photometric_cd_suffix_preserved(self):
        # 0.14.1 (Fix A): XP12 photometric intensities carry a candela
        # suffix (765000cd).  The suffix is kept VERBATIM in the params
        # and the record is flagged — 0.14.0 (B1) dropped it here and
        # the re-export lost the unit.  The P13 patch hook strips the
        # suffix only for XPlane2Blender's own float() validation at
        # export time.  Non-numeric tokens (datarefs) and other
        # suffixes pass through untouched.
        lines = (
            "LIGHT_PARAM airplane_landing_bb 0 0 0 0.76 0.65 0.57 1 765000cd "
            "-0.99 -0.01 0.00 0.96\n"
            "LIGHT_PARAM airplane_nav_pm 0 0 0 0.02 0.73 0.36 0 750cd "
            "0.46 0.05 0.88 0.34\n"
        )
        with TempObj(self._obj_with_lines(lines)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(len(parsed.lights), 2)
        self.assertEqual(parsed.lights[0].params,
                         "0.76 0.65 0.57 1 765000cd -0.99 -0.01 0.00 0.96")
        self.assertEqual(parsed.lights[1].params,
                         "0.02 0.73 0.36 0 750cd 0.46 0.05 0.88 0.34")
        self.assertTrue(parsed.lights[0].photometric_cd)
        self.assertTrue(parsed.lights[1].photometric_cd)
        self.assertTrue(any("photometric 'cd'" in w for w in parsed.warnings))
        self.assertTrue(any("2 LIGHT_PARAM" in w for w in parsed.warnings))

    def test_light_param_cd_suffix_only_numeric_tokens(self):
        # A token like "g1000n1" ends in a letter but is not a number
        # with a cd suffix — it must survive verbatim.  The numeric
        # "100cd" token keeps its suffix too (0.14.1, Fix A).
        lines = ("LIGHT_PARAM airplane_generic_pm 0 0 0 1 0 0 0 100cd "
                 "sim/test/dref\n")
        with TempObj(self._obj_with_lines(lines)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(parsed.lights[0].params, "1 0 0 0 100cd sim/test/dref")
        self.assertTrue(parsed.lights[0].photometric_cd)

    def test_light_param_empty_params_skipped_with_warning(self):
        lines = "LIGHT_PARAM airplane_nav_left_size -5.39 0.78 0.85\n"
        with TempObj(self._obj_with_lines(lines)) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.lights), 0)
        self.assertEqual(parsed.lights_skipped_empty_params, 1)
        self.assertTrue(any("LIGHT_PARAM" in w for w in parsed.warnings))

    def test_vlight_and_lights_table(self):
        lines = "LIGHTS 0 2\nVLIGHT 1 2 3 1 0 0\nVLIGHT 4 5 6 0 1 0\n"
        with TempObj(self._obj_with_lines(lines)) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.lights_table, (0, 2))
        self.assertEqual([l.kind for l in parsed.lights], ["vlight", "vlight"])
        self.assertEqual(parsed.lights[0].color, (1.0, 0.0, 0.0))
        self.assertEqual(parsed.lights[1].position, (4.0, 5.0, 6.0))

    def test_light_inside_keyed_block_resolves_to_keyed_node(self):
        # Cessna lights.obj pattern: static trans, keyed rotate, static
        # trans, then LIGHT_PARAM lines inside the block.
        lines = (
            "ANIM_begin\n"
            "ANIM_trans -0.003 0.649 6.062 -0.003 0.649 6.062 0 0 none\n"
            "ANIM_rotate 0 -0.884 -0.466 15 -15 -20 20 sim/test/rudder\n"
            "ANIM_trans 0.003 -0.649 -6.062 0.003 -0.649 -6.062 0 0 none\n"
            "LIGHT_PARAM airplane_nav_tail_size 0 1.48 6.78 0.50 0.40\n"
            "ANIM_end\n"
        )
        with TempObj(self._obj_with_lines(lines)) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(
            [n.kind for n in parsed.anim_nodes],
            ["root", "static", "keyed_rot", "static"])
        light = parsed.lights[0]
        # The light sits under the static node whose parent is the keyed
        # rotation; the Blender side walks up to the keyed carrier.
        self.assertEqual(light.node, 3)
        self.assertEqual(parsed.anim_nodes[3].parent, 2)
        self.assertFalse(light.pending)

    def test_light_level_batches_and_reset(self):
        lines = (
            "ATTR_light_level 0 1 sim/test/level_a\n"
            "TRIS 0 3\n"
            "ATTR_light_level 0 0.5 sim/test/level_b 800\n"
            "TRIS 0 3\n"
            "ATTR_light_level_reset\n"
            "TRIS 0 3\n"
        )
        with TempObj(self._obj_with_lines(lines)) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.light_levels), 2)
        self.assertEqual(
            (parsed.light_levels[0].v1, parsed.light_levels[0].v2,
             parsed.light_levels[0].dataref, parsed.light_levels[0].brightness),
            (0.0, 1.0, "sim/test/level_a", None))
        self.assertEqual(parsed.light_levels[1].brightness, 800.0)
        # The helper appends one final TRIS after the reset, still -1.
        self.assertEqual(list(parsed.light_level_tri), [0, 1, -1, -1])

    def test_light_level_does_not_set_cockpit(self):
        lines = "ATTR_light_level 0 1 sim/test/level\nTRIS 0 3\n"
        with TempObj(self._obj_with_lines(lines)) as path:
            parsed = parse_xplane_obj(path)
        self.assertFalse(parsed.is_cockpit)


class HiddenTriangleWarningTests(unittest.TestCase):
    """0.9.0: warn when few triangles are visible but many are hidden
    (plain C172 cockpit: 4 visible + 6,556 hidden)."""

    def test_thresholds(self):
        from xplane_obj_importer.parser import hidden_triangle_warning
        # The real C172 cockpit case, and the rule boundary.
        self.assertIn("4 visible", hidden_triangle_warning(4, 6556))
        self.assertIn("Include Hidden Geometry", hidden_triangle_warning(4, 6556))
        self.assertIsNone(hidden_triangle_warning(100, 101))
        self.assertIsNone(hidden_triangle_warning(100, 1000))
        self.assertIsNone(hidden_triangle_warning(0, 0))
        self.assertIsNone(hidden_triangle_warning(50, 500))
        self.assertIsNotNone(hidden_triangle_warning(99, 1000))
        self.assertIsNotNone(hidden_triangle_warning(0, 101))

    def test_real_c172_cockpit_counts(self):
        # The plain (non-G1000) C172 cockpit hides almost everything
        # behind ATTR_draw_disable: 4 visible + 6,556 hidden triangles.
        # 0.10.0: the 6,536 hidden triangles carrying a manipulator are
        # now imported as no-draw click-spots, so only 20 hidden
        # triangles are actually skipped — but the warning still fires
        # (4 visible vs 6,556 hidden in total).
        path = _real_obj("Cessna 172SP", "Cessna_172SP_cockpit.obj")
        if path is None:
            self.skipTest("real Cessna 172SP not available")
        parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.emitted_triangles, 6540)
        self.assertEqual(parsed.skipped_hidden_triangles, 20)
        self.assertEqual(parsed.hidden_manip_triangles, 6536)
        self.assertEqual(parsed.emitted_hidden_triangles, 6536)
        from xplane_obj_importer.parser import hidden_triangle_warning
        self.assertIsNotNone(hidden_triangle_warning(
            parsed.emitted_triangles - parsed.emitted_hidden_triangles,
            parsed.skipped_hidden_triangles + parsed.emitted_hidden_triangles))

    def test_hidden_manip_census_cockpits(self):
        # 0.10.0 (ERROR-HUNT #1): hidden click-spot triangles per cockpit
        # file — these are the manipulators the 0.9.0 importer lost.
        cases = [
            ("Baron B58", "Baron_58_cockpit.obj", 2508),
            ("KingAir C90B", "C90B_cockpit.obj", 11296),
            ("McDonnell Douglas MD-80", "MD80_cockpit.obj", 8486),
            ("Boeing B737-800", "b738_cockpit.obj", 5347),
        ]
        for folder, filename, expected in cases:
            path = _real_obj(folder, filename)
            if path is None:
                self.skipTest(f"{filename} not available")
            parsed = parse_xplane_obj(path)
            self.assertEqual(parsed.hidden_manip_triangles, expected,
                             filename)

    def test_second_rule_fires_for_md80_shape(self):
        # 0.10.0: MD80 (641 visible + 8,796 hidden) was missed by the
        # 0.9.0 rule because its visible count is above 100.
        from xplane_obj_importer.parser import hidden_triangle_warning
        self.assertIsNotNone(hidden_triangle_warning(641, 8796))
        self.assertIsNotNone(hidden_triangle_warning(570, 6963))
        self.assertIsNotNone(hidden_triangle_warning(372, 11190))
        # Mostly-visible files still do not warn.
        self.assertIsNone(hidden_triangle_warning(55996, 2584))
        self.assertIsNone(hidden_triangle_warning(28538, 11492))


class CockpitDeviceTests(unittest.TestCase):
    @staticmethod
    def parse_with(prefix):
        text = HEADER + prefix + (vt(0, 0, 0) + vt(0, 1, 0) + vt(0, 0, 1) + "IDX10 0 1 2\nTRIS 0 3\n")
        with TempObj(text) as path:
            return parse_xplane_obj(path)

    def test_attr_cockpit_device_is_a_cockpit_signal(self):
        # 0.8.0 (DETECTION-DESIGN.md E9): ATTR_cockpit_device was a bare
        # pass in 0.7.0; it is now recorded as a Tier-1 cockpit signal.
        # It does NOT set a cockpit material mode (unlike ATTR_cockpit it
        # is not a dynamic panel texture) — see test_cockpit_modes above.
        p = self.parse_with("TEXTURE a.png\nATTR_cockpit_device CDU739_1 0 10 1\n")
        self.assertTrue(p.is_cockpit)
        self.assertEqual(p.cockpit_sources, ["ATTR_cockpit_device"])
        self.assertEqual(p.cockpit_device_lines, 1)
        self.assertIsNone(p.material_specs[0].cockpit_mode)

    def test_cockpit_sources_record_each_signal_once(self):
        p = self.parse_with(
            "GLOBAL_cockpit_lit\nATTR_cockpit\nATTR_cockpit\n"
            "ATTR_manip_command hand sim/test/cmd\n"
        )
        self.assertTrue(p.is_cockpit)
        self.assertEqual(
            p.cockpit_sources,
            ["GLOBAL_cockpit_lit", "ATTR_cockpit", "manipulator"])


# ---------------------------------------------------------------------------
# 0.8.0: .acf parsing
# ---------------------------------------------------------------------------

class AcfTests(unittest.TestCase):
    def _aircraft(self, acf_text, files):
        """Create a fake aircraft folder: {dir, acf path}.  ``files`` maps
        a path relative to the aircraft folder to its content."""
        tmp = tempfile.mkdtemp(prefix="xp_acf_test_")
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        for rel, content in files.items():
            path = os.path.join(tmp, *rel.replace("\\", "/").split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(content.encode("utf-8"))
        acf_path = os.path.join(tmp, "Test.acf")
        with open(acf_path, "wb") as handle:
            handle.write(acf_text.encode("utf-8"))
        return tmp, acf_path

    @staticmethod
    def _acf(slot_lines):
        text = "I\n1100 Version\nACF\n\nPROPERTIES_BEGIN\n"
        for slot, entries in slot_lines:
            for key, value in entries:
                text += f"P _obja/{slot}/{key} {value}\n"
        text += "PROPERTIES_END\n"
        return text

    def test_slots_flags_offsets_and_resolution(self):
        acf_text = self._acf([
            (0, [("_v10_att_file_stl", "../Test_cockpit.obj"),
                 ("_obj_flags", "4109"),
                 ("_v10_att_x_acf_prt_ref", "1.0"),
                 ("_v10_att_y_acf_prt_ref", "-4.4"),
                 ("_v10_att_z_acf_prt_ref", "14.6"),
                 ("_v10_att_the_ref", "2.5"),
                 ("_v10_att_psi_ref", "0.0"),
                 ("_v10_att_phi_ref", "-1.0"),
                 ("_v10_att_part", "-1")]),
            (1, [("_v10_att_file_stl", "cockpit_1.obj"),
                 ("_obj_flags", "1161"),
                 ("_obj_hide_dataref", "sim/test/hide[0]")]),
            (2, [("_v10_att_file_stl", "sub\\nested.obj"),
                 ("_obj_flags", "528"),
                 ("_v10_att_part", "18")]),
        ])
        _, acf_path = self._aircraft(acf_text, {
            "Test_cockpit.obj": HEADER + "TRIS 0 0\n",
            "objects/cockpit_1.obj": HEADER,
            "objects/sub/nested.obj": HEADER,
        })
        acf = parse_acf(acf_path)
        self.assertEqual([s.slot for s in acf.slots], [0, 1, 2])
        s0, s1, s2 = acf.slots
        self.assertEqual(s0.raw_path, "../Test_cockpit.obj")
        self.assertTrue(s0.resolved_path.endswith("Test_cockpit.obj"))
        self.assertEqual(s0.flags, 4109)
        self.assertTrue(s0.is_cockpit)
        self.assertFalse(s0.is_wreckage)
        self.assertEqual(s0.offset, (1.0, -4.4, 14.6))
        self.assertEqual(s0.rotation, (2.5, 0.0, -1.0))
        self.assertEqual(s1.hide_dataref, "sim/test/hide[0]")
        # Backslashes in the stored path are normalised, not rejected.
        self.assertEqual(s2.raw_path, "sub\\nested.obj")
        self.assertTrue(s2.resolved_path.endswith(os.path.join("sub", "nested.obj")))
        self.assertTrue(s2.is_wreckage)
        self.assertEqual(s2.part, 18)
        self.assertEqual(acf.missing, [])

    def test_slots_are_sorted_numerically_not_alphabetically(self):
        # Plane Maker writes _obja/10 before _obja/2 (alphabetical); the
        # import order — and "lowest slot wins" dedupe — needs numeric.
        text = ("I\n1100 Version\nACF\n\nPROPERTIES_BEGIN\n"
                "P _obja/10/_v10_att_file_stl b.obj\n"
                "P _obja/2/_v10_att_file_stl a.obj\n"
                "P _obja/1/_v10_att_file_stl c.obj\n"
                "PROPERTIES_END\n")
        _, acf_path = self._aircraft(text, {
            "objects/a.obj": HEADER, "objects/b.obj": HEADER,
            "objects/c.obj": HEADER,
        })
        acf = parse_acf(acf_path)
        self.assertEqual([s.slot for s in acf.slots], [1, 2, 10])
        self.assertEqual([s.raw_path for s in acf.slots],
                         ["c.obj", "a.obj", "b.obj"])

    def test_dedupe_keeps_lowest_slot_and_both_flags(self):
        acf_text = self._acf([
            (0, [("_v10_att_file_stl", "../Same_cockpit.obj"),
                 ("_obj_flags", "4109")]),
            (5, [("_v10_att_file_stl", "other.obj"),
                 ("_obj_flags", "1161")]),
            (39, [("_v10_att_file_stl", "../Same_cockpit.obj"),
                  ("_obj_flags", "2061")]),
        ])
        _, acf_path = self._aircraft(acf_text, {
            "Same_cockpit.obj": HEADER, "objects/other.obj": HEADER,
        })
        acf = parse_acf(acf_path)
        self.assertEqual(len(acf.slots), 3)
        self.assertEqual(len(acf.unique_slots), 2)
        self.assertEqual(acf.unique_slots[0].slot, 0)
        kept = acf.unique_slots[0]
        self.assertEqual([s.slot for s in acf.slots_for_path(kept.resolved_path)],
                         [0, 39])
        self.assertEqual(acf.combined_flags(kept.resolved_path), 4109 | 2061)

    def test_missing_file_is_collected_not_fatal(self):
        acf_text = self._acf([
            (0, [("_v10_att_file_stl", "gone.obj"), ("_obj_flags", "0")]),
            (1, [("_v10_att_file_stl", "here.obj"), ("_obj_flags", "0")]),
            (2, [("_v10_att_file_stl", "gone.obj"), ("_obj_flags", "0")]),
        ])
        _, acf_path = self._aircraft(acf_text, {"objects/here.obj": HEADER})
        acf = parse_acf(acf_path)
        self.assertEqual(acf.missing, ["gone.obj"])
        self.assertEqual([s.slot for s in acf.slots], [0, 1, 2])
        self.assertIsNone(acf.slots[0].resolved_path)
        self.assertIsNotNone(acf.slots[1].resolved_path)
        self.assertEqual(len(acf.unique_slots), 1)

    def test_verbatim_path_is_never_corrected(self):
        # C172 slot 6 is literally "cocke.obj" — a real file.  The
        # resolver must use the stored string verbatim.
        acf_text = self._acf([
            (6, [("_v10_att_file_stl", "cocke.obj"), ("_obj_flags", "1161")]),
        ])
        _, acf_path = self._aircraft(acf_text, {"objects/cocke.obj": HEADER})
        acf = parse_acf(acf_path)
        self.assertEqual(acf.slots[0].raw_path, "cocke.obj")
        self.assertTrue(acf.slots[0].resolved_path.endswith("cocke.obj"))
        self.assertEqual(acf.missing, [])

    def test_binary_acf_is_rejected(self):
        tmp = tempfile.mkdtemp(prefix="xp_acf_bin_")
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        path = os.path.join(tmp, "old.acf")
        with open(path, "wb") as handle:
            handle.write(b"I\n900 Version\nACF\n\x00\x01\x02binary")
        with self.assertRaises(XPlaneObjError) as ctx:
            parse_acf(path)
        self.assertIn("binary", str(ctx.exception))

    def test_non_obj_attachments_are_skipped(self):
        acf_text = self._acf([
            (0, [("_v10_att_file_stl", "weapon.wpn"), ("_obj_flags", "0")]),
            (1, [("_v10_att_file_stl", "real.obj"), ("_obj_flags", "0")]),
        ])
        _, acf_path = self._aircraft(acf_text, {"objects/real.obj": HEADER})
        acf = parse_acf(acf_path)
        self.assertEqual(acf.skipped_non_obj, ["weapon.wpn"])
        self.assertEqual([s.slot for s in acf.slots], [1])

    def test_section_counts_and_panels_are_recorded(self):
        text = ("I\n1100 Version\nACF\n\nPROPERTIES_BEGIN\n"
                "P _lite/count 8\nP _part/count 95\nP _wing/count 56\n"
                "P _gear/count 10\nP _obja/count 1\n"
                "P _obja/0/_v10_att_file_stl only.obj\n"
                "PROPERTIES_END\nPANEL_2D_BEGIN\nPANEL_2D_END\n"
                "PANEL_3D_BEGIN\nPANEL_3D_END\n")
        _, acf_path = self._aircraft(text, {"objects/only.obj": HEADER})
        acf = parse_acf(acf_path)
        self.assertEqual(acf.count_declared, 1)
        self.assertEqual(acf.section_counts,
                         {"_lite": 8, "_part": 95, "_wing": 56, "_gear": 10})
        self.assertTrue(acf.has_panel_3d)
        self.assertTrue(acf.has_panel_2d)

    def test_unreferenced_objs_are_reported(self):
        # 0.14.1 (FIX-B): *.obj files in the aircraft folder that no
        # slot references (the F-14's F-14D_hud_image.obj) are listed
        # in acf.unreferenced so the .acf operator can import them
        # anyway; referenced files — including ones in subfolders —
        # are never listed there.
        acf_text = self._acf([
            (0, [("_v10_att_file_stl", "body.obj"), ("_obj_flags", "0")]),
            (1, [("_v10_att_file_stl", "sub/prefill.obj"),
                 ("_obj_flags", "289")]),
        ])
        _, acf_path = self._aircraft(acf_text, {
            "body.obj": HEADER,
            "sub/prefill.obj": HEADER,
            "objects/hud_image.obj": HEADER,
            "objects/sub/extra.obj": HEADER,
        })
        acf = parse_acf(acf_path)
        self.assertEqual(len(acf.slots), 2)
        self.assertTrue(acf.slots[1].is_prefill)
        self.assertEqual(acf.slots[1].flags, 289)
        self.assertEqual(
            [os.path.basename(p) for p in acf.unreferenced],
            ["hud_image.obj", "extra.obj"])
        self.assertTrue(all(os.path.isabs(p) for p in acf.unreferenced))

    def test_no_unreferenced_when_everything_is_listed(self):
        acf_text = self._acf([
            (0, [("_v10_att_file_stl", "only.obj"), ("_obj_flags", "0")]),
        ])
        _, acf_path = self._aircraft(acf_text, {"objects/only.obj": HEADER})
        acf = parse_acf(acf_path)
        self.assertEqual(acf.unreferenced, [])

    def test_real_c172_acf(self):
        path = _real_aircraft_acf()
        if path is None:
            self.skipTest("Cessna 172SP .acf not available")
        acf = parse_acf(path)
        self.assertEqual(len(acf.slots), 40)
        self.assertEqual(len(acf.unique_slots), 39)
        self.assertEqual(acf.missing, [])
        self.assertEqual(acf.slots[0].raw_path, "../Cessna_172SP_cockpit.obj")
        self.assertEqual(acf.slots[0].flags, 4109)
        self.assertTrue(acf.slots[0].is_cockpit)
        # The VM fixture and the stock Windows C172 use different filenames.
        with open(path, encoding="latin-1") as source:
            slot6 = next(line.split(None, 2)[2].strip() for line in source
                         if line.startswith("P _obja/6/_v10_att_file_stl "))
        self.assertIn(slot6, ("cocke.obj", "cockpit_panel.obj"))
        self.assertEqual(acf.slots[6].raw_path, slot6)
        self.assertEqual(os.path.basename(acf.slots[6].resolved_path), slot6)
        self.assertEqual(acf.slots[34].raw_path, "lights.obj")
        self.assertEqual(acf.slots[34].flags, 64)
        wreckage = [s for s in acf.slots if s.is_wreckage]
        self.assertEqual([s.slot for s in wreckage], [35, 36, 37, 38])
        self.assertEqual(
            [s.slot for s in acf.slots_for_path(acf.slots[0].resolved_path)],
            [0, 39])
        self.assertEqual(
            sum(1 for s in acf.slots if s.hide_dataref), 19)
        self.assertEqual(acf.section_counts.get("_lite"), 8)
        self.assertTrue(all(s.offset == (0.0, 0.0, 0.0) for s in acf.slots))
        self.assertTrue(acf.has_panel_3d)


class Acf081Tests(unittest.TestCase):
    """0.8.1: path fallbacks, _lite parsing, emitters, numpy equivalence."""

    def _aircraft(self, acf_text, files):
        tmp = tempfile.mkdtemp(prefix="xp_acf081_test_")
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        for rel, content in files.items():
            path = os.path.join(tmp, *rel.replace("\\", "/").split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(content.encode("utf-8"))
        acf_path = os.path.join(tmp, "Test.acf")
        with open(acf_path, "wb") as handle:
            handle.write(acf_text.encode("utf-8"))
        return tmp, acf_path

    @staticmethod
    def _acf(slot_lines, extra=""):
        text = "I\n1100 Version\nACF\n\nPROPERTIES_BEGIN\n"
        for slot, entries in slot_lines:
            for key, value in entries:
                text += f"P _obja/{slot}/{key} {value}\n"
        text += extra
        text += "PROPERTIES_END\n"
        return text

    def test_dotdot_path_resolves_via_objects_parent(self):
        # The G1000 case: the .acf lives in the aircraft folder, the OBJ
        # is referenced as ../Cessna_172SP_G1000_cockpit.obj and the file
        # sits in the aircraft folder itself (reached via objects/..).
        acf_text = self._acf([
            (0, [("_v10_att_file_stl", "../Cockpit.obj"), ("_obj_flags", "0")]),
        ])
        _, acf_path = self._aircraft(acf_text, {
            "Cockpit.obj": HEADER + "TRIS 0 0\n",
            "objects/dummy.obj": HEADER,
        })
        acf = parse_acf(acf_path)
        self.assertEqual(acf.missing, [])
        self.assertTrue(acf.slots[0].resolved_path.endswith("Cockpit.obj"))

    def test_dot_path_resolves(self):
        acf_text = self._acf([
            (0, [("_v10_att_file_stl", "./sub.obj"), ("_obj_flags", "0")]),
        ])
        _, acf_path = self._aircraft(acf_text, {"objects/sub.obj": HEADER})
        acf = parse_acf(acf_path)
        self.assertEqual(acf.missing, [])
        self.assertTrue(acf.slots[0].resolved_path.endswith("sub.obj"))

    def test_bare_filename_fallback(self):
        # Plane Maker sometimes writes a path that only matches by
        # filename; X-Plane finds it, so the resolver must too.
        acf_text = self._acf([
            (0, [("_v10_att_file_stl", "somewhere/deep/nested.obj"),
                 ("_obj_flags", "0")]),
        ])
        _, acf_path = self._aircraft(acf_text, {"objects/nested.obj": HEADER})
        acf = parse_acf(acf_path)
        self.assertEqual(acf.missing, [])
        self.assertTrue(acf.slots[0].resolved_path.endswith("nested.obj"))

    def test_case_insensitive_fallback(self):
        # MD-80: the .acf references Wings.obj, the file on disk is
        # wings.obj (works on Windows, fails on case-sensitive Linux).
        acf_text = self._acf([
            (0, [("_v10_att_file_stl", "Wings.obj"), ("_obj_flags", "0")]),
        ])
        _, acf_path = self._aircraft(acf_text, {"objects/wings.obj": HEADER})
        acf = parse_acf(acf_path)
        self.assertEqual(acf.missing, [])
        expected = os.path.join(os.path.dirname(acf_path), "objects", "wings.obj")
        self.assertTrue(os.path.samefile(acf.slots[0].resolved_path, expected))
        if not os.path.exists(os.path.join(os.path.dirname(expected), "Wings.obj")):
            self.assertTrue(acf.slots[0].resolved_path.endswith("wings.obj"))

    def test_lite_entries_parsed(self):
        extra = (
            "P _lite/count 2\n"
            "P _lite/0/_lite_type landing\n"
            "P _lite/0/_rgb/0 1.0\nP _lite/0/_rgb/1 0.8\nP _lite/0/_rgb/2 0.7\n"
            "P _lite/0/_v10_att_x_acf_prt_ref 0.0\n"
            "P _lite/0/_v10_att_y_acf_prt_ref -7.9\n"
            "P _lite/0/_v10_att_z_acf_prt_ref 49.8\n"
            "P _lite/0/_v10_att_the_ref -3.0\n"
            "P _lite/0/_width 54.0\nP _lite/0/_dist 201.0\n"
            "P _lite/0/_hide 1\nP _lite/0/_v10_is_internal 32\n"
            "P _lite/1/_lite_type beacon_rotate\n"
            "P _lite/1/_v10_att_y_acf_prt_ref 5.9\n"
            "P _lite/1/_v10_att_z_acf_prt_ref 21.5\n"
        )
        acf_text = self._acf(
            [(0, [("_v10_att_file_stl", "only.obj"), ("_obj_flags", "0")])],
            extra=extra)
        _, acf_path = self._aircraft(acf_text, {"objects/only.obj": HEADER})
        acf = parse_acf(acf_path)
        self.assertEqual(len(acf.lights), 2)
        first, second = acf.lights
        self.assertEqual(first.lite_type, "landing")
        self.assertEqual(first.rgb, (1.0, 0.8, 0.7))
        self.assertEqual(first.position, (0.0, -7.9, 49.8))
        self.assertEqual(first.rotation, (-3.0, 0.0, 0.0))
        self.assertEqual(first.width, 54.0)
        self.assertEqual(first.dist, 201.0)
        self.assertEqual(first.hide, 1)
        self.assertEqual(first.is_internal, 32)
        self.assertEqual(second.lite_type, "beacon_rotate")
        self.assertEqual(second.position, (0.0, 5.9, 21.5))
        self.assertEqual(second.rgb, (1.0, 1.0, 1.0))

    def test_real_g1000_acf(self):
        path = _real_acf("Cessna_172SP_G1000.acf", "Cessna 172SP")
        if path is None:
            self.skipTest("Cessna_172SP_G1000.acf not available")
        acf = parse_acf(path)
        self.assertEqual(len(acf.slots), 27)
        self.assertEqual(len(acf.unique_slots), 26)
        self.assertEqual(acf.missing, [])
        self.assertEqual(acf.slots[0].raw_path,
                         "../Cessna_172SP_G1000_cockpit.obj")
        self.assertIsNotNone(acf.slots[0].resolved_path)
        self.assertEqual(len(acf.lights), 8)
        first = acf.lights[0]
        self.assertEqual(first.lite_type, "landing")
        self.assertAlmostEqual(first.position[0], -8.8, places=4)
        self.assertAlmostEqual(first.width, 20.0, places=4)

    def test_real_b738_acf(self):
        path = _real_acf("b738.acf", "Boeing B737-800")
        if path is None:
            self.skipTest("b738.acf not available")
        acf = parse_acf(path)
        self.assertEqual(len(acf.slots), 34)
        self.assertEqual(len(acf.unique_slots), 33)
        self.assertEqual(acf.missing, [])
        self.assertEqual(len(acf.lights), 1)
        light = acf.lights[0]
        self.assertEqual(light.lite_type, "landing")
        self.assertAlmostEqual(light.width, 54.0, places=4)
        self.assertAlmostEqual(light.dist, 201.0, places=4)
        # particles.obj is slot 33 and resolves (0.8.0 reported it failed).
        slot33 = [s for s in acf.slots if s.slot == 33]
        self.assertEqual(len(slot33), 1)
        self.assertTrue(slot33[0].resolved_path.endswith("particles.obj"))

    def test_real_md80_case_insensitive_slot(self):
        # MD-80 .acf references Wings.obj; the file on disk is wings.obj.
        path = _real_acf("MD80.acf", "McDonnell Douglas MD-80")
        if path is None:
            self.skipTest("MD80.acf not available")
        acf = parse_acf(path)
        wings = [s for s in acf.slots if s.raw_path.lower() == "wings.obj"]
        self.assertTrue(wings, "no Wings.obj slot in MD80.acf")
        self.assertIsNotNone(wings[0].resolved_path)
        self.assertEqual(acf.missing, [])

    def test_cg_read(self):
        # 0.13.0: parse_acf reads the CG (feet, authoring-point frame).
        text = ("I\n1100 Version\nACF\n\nPROPERTIES_BEGIN\n"
                "P acf/_cgY -1.500000000\n"
                "P acf/_cgZ 12.649999619\n"
                "P _obja/count 0\n"
                "PROPERTIES_END\n")
        _, acf_path = self._aircraft(text, {})
        acf = parse_acf(acf_path)
        self.assertEqual(acf.cg, (0.0, -1.5, 12.649999619))

    def test_cg_x_is_middle_of_range(self):
        # X is the middle of _cgX_lft/_cgX_rgt; 0.0 when both are absent.
        text = ("I\n1100 Version\nACF\n\nPROPERTIES_BEGIN\n"
                "P acf/_cgY 0.300000012\n"
                "P acf/_cgZ 3.299999952\n"
                "P acf/_cgX_lft -1.0\n"
                "P acf/_cgX_rgt 1.0\n"
                "P _obja/count 0\n"
                "PROPERTIES_END\n")
        _, acf_path = self._aircraft(text, {})
        acf = parse_acf(acf_path)
        self.assertEqual(acf.cg, (0.0, 0.300000012, 3.299999952))
        text2 = ("I\n1100 Version\nACF\n\nPROPERTIES_BEGIN\n"
                 "P acf/_cgY 0.3\n"
                 "P acf/_cgZ 3.3\n"
                 "P acf/_cgX_lft -0.5\n"
                 "P acf/_cgX_rgt 1.5\n"
                 "P _obja/count 0\n"
                 "PROPERTIES_END\n")
        _, acf_path2 = self._aircraft(text2, {})
        self.assertEqual(parse_acf(acf_path2).cg, (0.5, 0.3, 3.3))

    def test_cg_absent_is_none(self):
        # A hand-written .acf with no CG keys at all: cg is None.
        text = ("I\n1100 Version\nACF\n\nPROPERTIES_BEGIN\n"
                "P _obja/count 0\n"
                "PROPERTIES_END\n")
        _, acf_path = self._aircraft(text, {})
        self.assertIsNone(parse_acf(acf_path).cg)

    def test_light_param_line_no(self):
        # 0.13.0: LIGHT_* records carry their 1-based source line, so
        # the LIGHT_PARAM short-list warning can name the line.
        text = (HEADER + "POINT_COUNTS\t0\t0\t1\t0\n"
                "LIGHT_PARAM\tfoo\t0 0 0 1 2 3\n"
                "LIGHT_NAMED\tbar\t1 2 3\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.lights), 2)
        self.assertEqual(parsed.lights[0].line_no, 5)
        self.assertEqual(parsed.lights[1].line_no, 6)


def _real_acf(filename, aircraft_folder):
    """A Laminar .acf: XP_C172_DIR's parent, the VM assembly, the repo
    test data, or the Windows X-Plane 11 install (PC).  None when
    unavailable."""
    candidates = []
    c172_dir = os.environ.get("XP_C172_DIR", "")
    if c172_dir:
        candidates.append(os.path.join(
            os.path.dirname(c172_dir), aircraft_folder, filename))
    candidates.append(os.path.join(
        ROOT, "aircraft", aircraft_folder, filename))
    candidates.append(os.path.join(
        ROOT, "test", "aircraft", aircraft_folder, filename))
    candidates.append(
        os.path.join(r"D:\SteamLibrary\steamapps\common\X-Plane 11"
                     r"\Aircraft\Laminar Research", aircraft_folder, filename))
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


class EmitterTests(unittest.TestCase):
    """0.8.1: particle EMITTER / PARTICLE_SYSTEM parsing."""

    _PARTICLES = (
        HEADER
        + "TEXTURE\twhite.png\n"
        + "POINT_COUNTS\t0\t0\t0\t0\n"
        + "PARTICLE_SYSTEM\taircraft_particles.pss\n"
        + "ANIM_begin\n"
        + "EMITTER\tapu_effects\t0.0\t0.77\t37.63\t0\t0\t0\t0\n"
        + "ANIM_trans\t-4.5\t-1.0\t-13.0\tsim/flightmodel/position/local_x\n"
        + "ANIM_trans_begin\n"
        + "EMITTER\tengine_inlet_cond\t-0.3493\t-1.0753\t-3.4816\t0\t0\t0\t0\n"
        + "ANIM_trans_end\n"
        + "ANIM_end\n"
    )

    def test_emitters_parsed_with_names_positions_and_nodes(self):
        with TempObj(self._PARTICLES) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(parsed.emitted_triangles, 0)
        self.assertEqual(parsed.particle_system, "aircraft_particles.pss")
        self.assertEqual(len(parsed.emitters), 2)
        first, second = parsed.emitters
        self.assertEqual(first.name, "apu_effects")
        self.assertEqual(first.position, (0.0, 0.77, 37.63))
        self.assertEqual(first.node, 0)
        self.assertEqual(second.name, "engine_inlet_cond")
        # The ANIM_trans with a dataref creates keyed node 1; the
        # ANIM_trans_begin attaches to it (no second node).
        self.assertEqual(second.node, 1)
        # World position: the second emitter sits under a static
        # ANIM_trans, so its Blender world position carries it.
        self.assertNotEqual(second.world_position_blender,
                            (second.position[0], -second.position[2],
                             second.position[1]))
        # 0.10.0: EMITTER is no longer counted as ignored — it carries
        # export data now (PARTICLE-DESIGN §5.2).
        self.assertIsNone(parsed.ignored_commands.get("EMITTER"))
        self.assertEqual(parsed.ignored_commands.get("PARTICLE_SYSTEM"), 1)
        self.assertEqual(parsed.as_dict()["emitters"], 2)

    def test_emitters_are_a_rig_signal(self):
        with TempObj(self._PARTICLES) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        detection = _detect_import_settings(parsed, path)
        self.assertTrue(detection.rig)
        self.assertEqual(detection.emitters, 2)
        self.assertIn("particle emitter", detection.signals[0])

    def test_malformed_emitter_is_warned_not_fatal(self):
        with TempObj(HEADER + "EMITTER\tshort\n") as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.emitters, [])
        self.assertTrue(any("EMITTER" in w for w in parsed.warnings))

    def test_emitter_direction_and_index(self):
        # 0.10.0 (PARTICLE-DESIGN §5.2/§6.2): direction (psi, the, phi)
        # and the trailing index are parsed; a non-integer 9th word
        # keeps the record with index=None; non-numeric angles drop it.
        text = (
            HEADER
            + "EMITTER\ta\t0\t0\t0\t179\t3\t0\t0\n"
            + "EMITTER\tb\t1\t2\t3\t0\t0\t0\n"
            + "EMITTER\tc\t1\t2\t3\t0\t0\t0\tnot_an_int\n"
            + "EMITTER\td\t1\t2\t3\tx\ty\tz\n"
            + "EMITTER\te\t1\t2\t3\t0\t0\n"
        )
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual([e.name for e in parsed.emitters], ["a", "b", "c"])
        a, b, c = parsed.emitters
        self.assertEqual(a.direction, (179.0, 3.0, 0.0))
        self.assertEqual(a.index, 0)
        self.assertEqual(b.direction, (0.0, 0.0, 0.0))
        self.assertIsNone(b.index)
        self.assertIsNone(c.index)
        self.assertEqual(len(parsed.warnings), 3)

    def test_real_b738_particles(self):
        path = _real_obj("Boeing B737-800", "objects", "particles",
                         "particles.obj")
        if path is None:
            self.skipTest("B738 particles.obj not available")
        parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(parsed.emitted_triangles, 0)
        self.assertEqual(len(parsed.emitters), 13)
        self.assertEqual(parsed.particle_system, "aircraft_particles.pss")
        by_name = {}
        for emitter in parsed.emitters:
            by_name.setdefault(emitter.name, []).append(emitter)
        apu = by_name["apu_effects"][0]
        self.assertEqual(apu.position, (0.0, 0.77, 37.63))
        self.assertEqual(apu.direction, (0.0, 0.0, 0.0))
        self.assertIsNone(apu.index)
        self.assertEqual(apu.node, 0)
        self.assertEqual(by_name["engine_contrail_L"][0].index, 0)
        self.assertEqual(by_name["engine_contrail_R"][0].index, 1)
        # wingtip_vortex_L sits 4 ANIM blocks deep (wing flex + flap):
        # its node ancestry must carry both datarefs.
        vortex = by_name["wingtip_vortex_L"][0]
        chain = []
        node = parsed.anim_nodes[vortex.node]
        while node is not None:
            chain.append(node.dataref)
            node = (parsed.anim_nodes[node.parent]
                    if node.parent is not None else None)
        self.assertIn("sim/flightmodel2/wing/wing_tip_deflection_deg[2]",
                      chain)
        self.assertIn("sim/flightmodel2/wing/flap2_deg[2]", chain)
        detection = _detect_import_settings(parsed, path)
        self.assertTrue(detection.rig)

    def test_real_c90b_particles(self):
        path = _real_obj("KingAir C90B", "objects", "particles",
                         "particles.obj")
        if path is None:
            self.skipTest("C90B particles.obj not available")
        parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(parsed.emitted_triangles, 0)
        self.assertEqual(len(parsed.emitters), 18)
        self.assertEqual(parsed.particle_system, "kingair_particles.pss")
        exhaust = [e for e in parsed.emitters if e.name == "Turbo_Exhaust"]
        self.assertEqual(len(exhaust), 4)
        self.assertEqual(exhaust[0].direction, (179.0, 3.0, 0.0))
        self.assertEqual(exhaust[0].index, 0)
        self.assertEqual(exhaust[2].direction, (179.0, 0.0, 0.0))
        self.assertEqual(exhaust[2].index, 1)
        self.assertTrue(all(e.node == 0 for e in parsed.emitters))
        detection = _detect_import_settings(parsed, path)
        self.assertTrue(detection.rig)


class MagnetTests(unittest.TestCase):
    """0.10.0: MAGNET lines are parsed (ERROR-HUNT #2), not ignored."""

    _MAGNETS = (
        HEADER
        + "TEXTURE\twhite.png\n"
        + "ANIM_begin\n"
        + "ANIM_trans\t1.0\t2.0\t3.0\tsim/test/x\n"
        + "ANIM_trans_begin\n"
        + "MAGNET\tmagnet\txpad\t0.0001\t0.0\t0.0\t10\t20\t30\n"
        + "ANIM_trans_end\n"
        + "ANIM_end\n"
        + "MAGNET\tflash\txpad|flashlight\t0.5\t0.25\t-1.0\n"
        + "MAGNET\tshort\n"
    )

    def test_magnets_parsed_with_names_types_positions_and_angles(self):
        with TempObj(self._MAGNETS) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(len(parsed.magnets), 2)
        first, second = parsed.magnets
        self.assertEqual(first.debug_name, "magnet")
        self.assertEqual(first.magnet_type, "xpad")
        self.assertEqual(first.position, (0.0001, 0.0, 0.0))
        self.assertEqual(first.direction, (10.0, 20.0, 30.0))
        # Inside the ANIM_trans block: the effective position is the
        # carrier pivot (1, 2, 3), not the local (0.0001, 0, 0).
        self.assertEqual(first.node, 1)
        self.assertAlmostEqual(first.world_position_blender[0], 1.0001, places=4)
        self.assertAlmostEqual(first.world_position_blender[1], -3.0, places=4)
        self.assertAlmostEqual(first.world_position_blender[2], 2.0, places=4)
        self.assertEqual(second.debug_name, "flash")
        self.assertEqual(second.magnet_type, "xpad|flashlight")
        self.assertEqual(second.direction, (0.0, 0.0, 0.0))
        self.assertEqual(second.node, 0)
        # Magnets are parsed, not ignored — and they mark the file
        # as cockpit (XP2B only writes them in a cockpit layer).
        self.assertIsNone(parsed.ignored_commands.get("MAGNET"))
        self.assertTrue(parsed.is_cockpit)
        self.assertIn("magnet", parsed.cockpit_sources)
        self.assertEqual(parsed.as_dict()["magnets"], 2)

    def test_malformed_magnet_is_warned_not_fatal(self):
        with TempObj(HEADER + "MAGNET\tshort\n") as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.magnets, [])
        self.assertTrue(any("MAGNET" in w for w in parsed.warnings))

    def test_real_c90b_cockpit_magnets(self):
        path = _real_obj("KingAir C90B", "C90B_cockpit.obj")
        if path is None:
            self.skipTest("C90B_cockpit.obj not available")
        parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertEqual(len(parsed.magnets), 2)
        for magnet in parsed.magnets:
            self.assertEqual(magnet.debug_name, "magnet")
            self.assertEqual(magnet.magnet_type, "xpad")
            self.assertEqual(magnet.direction, (0.0, 0.0, 0.0))


class SolidCameraTests(unittest.TestCase):
    """0.10.0: ATTR_solid_camera / ATTR_no_solid_camera (ERROR-HUNT #3)."""

    def test_solid_camera_is_material_state(self):
        text = (
            HEADER
            + "VT 0 0 0 1 0 0 0 0\nVT 0 0 1 1 0 0 1 0\nVT 0 1 0 1 0 0 0 1\n"
            + "VT 2 0 0 1 0 0 0 0\nVT 2 0 1 1 0 0 1 0\nVT 2 1 0 1 0 0 0 1\n"
            + "IDX10 0 1 2 3 4 5\n"
            + "ATTR_solid_camera\nTRIS 0 3\n"
            + "ATTR_no_solid_camera\nTRIS 3 3\n"
        )
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.material_specs), 2)
        self.assertTrue(parsed.material_specs[0].solid_camera)
        self.assertFalse(parsed.material_specs[1].solid_camera)
        self.assertIsNone(parsed.ignored_commands.get("ATTR_solid_camera"))
        self.assertIsNone(
            parsed.ignored_commands.get("ATTR_no_solid_camera"))

    def test_real_baron_solid_camera_lines(self):
        path = _real_obj("Baron B58", "Baron_58_cockpit.obj")
        if path is None:
            self.skipTest("Baron_58_cockpit.obj not available")
        parsed = parse_xplane_obj(path, collect_animations=True)
        solid = [s for s in parsed.material_specs if s.solid_camera]
        self.assertTrue(solid, "Baron cockpit must have solid-camera batches")
        # 0.10.0 probe (DESIGN-0.10 §2.2): the solid-camera batches must
        # align with the importer's mesh buckets — a bucket merges
        # batches and the exporter writes only the dominant material's
        # flag, so a mixed bucket would lose per-triangle state.  Bucket
        # key mirrors blender_import.py: (anim node, manip, light level,
        # draw_disabled).  Baron: 10 solid triangles, 0 mixed buckets.
        from collections import Counter, defaultdict
        buckets = defaultdict(Counter)
        for i, mat_index in enumerate(parsed.face_materials):
            spec = parsed.material_specs[int(mat_index)]
            key = (int(parsed.anim_tri_nodes[i]),
                   int(parsed.manip_tri[i]),
                   int(parsed.light_level_tri[i]),
                   bool(spec.draw_disabled))
            buckets[key][bool(spec.solid_camera)] += 1
        solid_tris = sum(v[True] for v in buckets.values())
        self.assertEqual(solid_tris, 10)
        mixed = {k: v for k, v in buckets.items() if len(v) > 1}
        self.assertEqual(mixed, {})


class DetentTests(unittest.TestCase):
    """0.10.0: duplicate dataref values (detent steps) are kept, in order.

    X-Plane allows two keys with the same dataref value and different
    outputs — a switch that snaps from one angle to another at exactly
    dataref 1.0.  The parser keeps every key; the importer (Blender
    side) gives each its own preview frame.  Fixture:
    test/synthetic/detent.obj (toggle-style rotate step, rudder-trim
    style translate step, and a plain control sharing the dataref).
    """

    @staticmethod
    def _fixture():
        return os.path.join(ROOT, "test", "synthetic", "detent.obj")

    def test_duplicate_keys_are_kept_in_file_order(self):
        parsed = parse_xplane_obj(self._fixture(), collect_animations=True)
        keyed = [n for n in parsed.anim_nodes if n.kind.startswith("keyed_")]
        self.assertEqual(len(keyed), 3)
        rot, trans, plain = keyed
        self.assertEqual(rot.kind, "keyed_rot")
        self.assertEqual([k[0] for k in rot.keys], [-1.0, 1.0, 1.0])
        self.assertEqual([k[1][0] for k in rot.keys], [-16.26, 0.0, 16.26])
        self.assertEqual(trans.kind, "keyed_trans")
        self.assertEqual([k[0] for k in trans.keys], [-1.0, 1.0, 1.0])
        self.assertEqual([k[1][0] for k in trans.keys],
                         [-0.0555, -0.0122, 0.0311])
        # The plain control sharing the dataref has no duplicates.
        self.assertEqual([k[0] for k in plain.keys], [-1.0, 1.0])

    def test_rest_pose_uses_the_step(self):
        # At dataref 0 the rotate step interpolates between its first two
        # keys: (-16.26 + 0.00) / 2 = -8.13 deg — the value the 0.9.0
        # dedup lost (it re-exported a straight line through 0 deg).
        parsed = parse_xplane_obj(self._fixture(), collect_animations=True)
        keyed = [n for n in parsed.anim_nodes if n.kind.startswith("keyed_")]
        rot, trans, _plain = keyed
        self.assertAlmostEqual(rot.rest_scalar, -8.13, places=5)
        self.assertAlmostEqual(trans.rest_translation[0], -0.03385, places=5)

    def test_keys_value_at_past_a_step_returns_pre_step_output(self):
        from xplane_obj_importer.parser import _keys_value_at
        keys = [(-1.0, (-16.26,)), (1.0, (0.0,)), (1.0, (16.26,))]
        # Past the step the last segment has zero dataref span; the
        # zero-span guard returns the first key of the pair (pre-step).
        self.assertEqual(_keys_value_at(keys, 2.0), (0.0,))


def _real_obj(aircraft_folder, *rel):
    """A real OBJ under a Laminar aircraft folder (same search as
    _real_acf).  None when unavailable."""
    candidates = []
    c172_dir = os.environ.get("XP_C172_DIR", "")
    if c172_dir:
        candidates.append(os.path.join(
            os.path.dirname(c172_dir), aircraft_folder, *rel))
    candidates.append(os.path.join(ROOT, "aircraft", aircraft_folder, *rel))
    candidates.append(os.path.join(ROOT, "test", "aircraft",
                                   aircraft_folder, *rel))
    candidates.append(os.path.join(
        r"D:\SteamLibrary\steamapps\common\X-Plane 11"
        r"\Aircraft\Laminar Research", aircraft_folder, *rel))
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


class NumpyEquivalenceTests(unittest.TestCase):
    """0.8.1: the numpy emit_tris fast path must be bit-identical to the
    pure-Python reference path (including -0.0 signs)."""

    _OBJ = (
        HEADER
        + "ANIM_trans\t1.0\t2.0\t3.0\n"  # static placement matrix
        + vt(0, 0, 0, 0, 0, 0)          # vertex 0: zero normal -> face normal
        + vt(1, 0, 0, 0, 0, 1, 0.1, 0.2)
        + vt(0, 1, 0, 0, 0, 1, 0.3, 0.4)
        + vt(1, 1, 0, 0, 0, 1, 0.5, 0.6)
        + vt(0, 0, 1, 0, 0, 1, 0.7, 0.8)
        + "IDX10\t0\t1\t2\t0\t2\t3\t1\t2\t4\n"
        + "TRIS\t0\t9\n"
        + "IDX10\t0\t1\t1\t9\t9\t9\n"   # degenerate + out of range
        + "TRIS\t9\t6\n"
    )

    def _parse_both(self, **kwargs):
        with TempObj(self._OBJ) as path:
            parser_module._NUMPY_MIN_TRIS = 10 ** 9
            try:
                pure = parse_xplane_obj(path, **kwargs)
            finally:
                parser_module._NUMPY_MIN_TRIS = 512
            parser_module._NUMPY_MIN_TRIS = 0
            try:
                fast = parse_xplane_obj(path, **kwargs)
            finally:
                parser_module._NUMPY_MIN_TRIS = 512
        return pure, fast

    def test_numpy_matches_pure_static(self):
        pure, fast = self._parse_both()
        self.assertEqual(pure.emitted_triangles, fast.emitted_triangles)
        self.assertEqual(pure.skipped_degenerate_triangles,
                         fast.skipped_degenerate_triangles)
        self.assertEqual(pure.skipped_invalid_triangles,
                         fast.skipped_invalid_triangles)
        for name in ("positions", "normals", "uvs", "face_materials",
                     "manip_tri", "light_level_tri"):
            self.assertEqual(bytes(getattr(pure, name)),
                             bytes(getattr(fast, name)), name)

    def test_numpy_matches_pure_rig(self):
        pure, fast = self._parse_both(collect_animations=True)
        self.assertEqual(bytes(pure.positions), bytes(fast.positions))
        self.assertEqual(bytes(pure.normals), bytes(fast.normals))
        self.assertEqual(bytes(pure.anim_tri_nodes), bytes(fast.anim_tri_nodes))

    def test_progress_callback_called(self):
        calls = []
        with TempObj(self._OBJ) as path:
            parse_xplane_obj(path, progress=lambda done, total: calls.append((done, total)))
        self.assertTrue(calls)
        self.assertEqual(calls[-1][0], calls[-1][1])
        self.assertGreater(calls[-1][1], 0)


class AcfOffsetTests(unittest.TestCase):
    def test_feet_to_blender_translation_only(self):
        # A-space feet -> Blender metres, (x, -z, y) x 0.3048, no permutation.
        m = acf_offset_matrix(1.0, 2.0, 3.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(m[3], 0.3048)
        self.assertAlmostEqual(m[7], -0.9144)
        self.assertAlmostEqual(m[11], 0.6096)
        for i in (0, 5, 10):
            self.assertAlmostEqual(m[i], 1.0)

    def test_lancair_style_offset(self):
        # ACF-STUDY.md §1.5: y = -4.4 ft (down), z = +14.6 ft (aft).
        m = acf_offset_matrix(0.0, -4.4, 14.6, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(m[3], 0.0)
        self.assertAlmostEqual(m[7], -14.6 * 0.3048)
        self.assertAlmostEqual(m[11], -4.4 * 0.3048)

    def test_rotation_is_conjugated_not_permuted(self):
        # Aircraft pitch +90 deg (the): Blender up (0,0,1) -> (0,-1,0)
        # (toward the tail).  A naive (x,-z,y) permutation of the offset
        # would swap "down" and "aft" instead.
        m = acf_offset_matrix(0.0, 0.0, 0.0, 90.0, 0.0, 0.0)
        up = (m[2], m[6], m[10])
        self.assertAlmostEqual(up[0], 0.0)
        self.assertAlmostEqual(up[1], -1.0)
        self.assertAlmostEqual(up[2], 0.0)

    def test_matrix_is_rigid_and_invertible(self):
        m = acf_offset_matrix(1.0, -4.4, 14.6, 2.5, 3.0, -1.0)
        inv = mat_inverse_rigid(m)
        product = mat_mul(m, inv)
        for i, expected in enumerate(IDENTITY):
            self.assertAlmostEqual(product[i], expected, places=9)


# ---------------------------------------------------------------------------
# 0.8.0: automatic identification
# ---------------------------------------------------------------------------

def _real_model_path(*rel):
    """A real OBJ under test/models (VM) or test/models (PC checkout)."""
    candidates = [os.path.join(ROOT, "test", "models", *rel)]
    env = os.environ.get("XP_TEST_MODELS")
    if env:
        candidates.insert(0, os.path.join(env, *rel))
    for path in candidates:
        if os.path.isfile(path):
            return path
    # Optional native X-Plane 11 installation instead of flattened VM fixtures.
    aircraft = os.environ.get("XP11_AIRCRAFT")
    if aircraft and len(rel) == 2:
        from pathlib import Path
        folders = {"KingAir-C90B": "KingAir C90B", "Cessna-172SP": "Cessna 172SP",
                   "Baron-B58": "Baron B58", "SF-50": "Cirrus SF-50"}
        folder, filename = rel
        base = Path(aircraft) / folders.get(folder, folder) / "objects"
        return next((str(p) for p in base.rglob(filename) if p.is_file()), None)
    return None


def _real_aircraft_acf():
    """The real Cessna 172SP .acf: repo test data, XP_C172_DIR, or the
    Windows X-Plane 11 install (PC).  None when unavailable."""
    candidates = [
        os.path.join(ROOT, "test", "aircraft", "Cessna-172SP",
                     "Cessna_172SP.acf"),
        os.environ.get("XP_C172_DIR", ""),
    ]
    if candidates[1]:
        candidates[1] = os.path.join(candidates[1], "Cessna_172SP.acf")
    candidates.append(
        r"D:\SteamLibrary\steamapps\common\X-Plane 11\Aircraft"
        r"\Laminar Research\Cessna 172SP\Cessna_172SP.acf")
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _detect_file(path, acf_flags=None):
    parsed = parse_xplane_obj(path, collect_animations=True, native_rest=True)
    return parsed, _detect_import_settings(parsed, path, acf_flags=acf_flags)


class DetectionTests(unittest.TestCase):
    def test_expected_outcomes_for_real_files(self):
        # DESIGN-0.8.md §3.2 table (plus the extra grounded rows from
        # DETECTION-DESIGN.md §2).  Light levels are distinct levels.
        cases = [
            ("Cessna-172SP/cockpit_panel.obj", True, True, "native", 21, 7, 0, 0, 6),
            ("Cessna-172SP/cockpit_1.obj", True, True, "native", 4, 0, 0, 0, 2),
            ("Cessna-172SP/gear.obj", True, True, "native", 13, 0, 0, 0, 0),
            ("Cessna-172SP/lights.obj", True, False, "native", 1, 0, 19, 0, 0),
            ("Cessna-172SP/cockpit_panel_G1000.obj", True, True, "native", 26, 0, 0, 0, 4),
            ("KingAir-C90B/C90B_cockpit2.obj", True, True, "native", 100, 0, 0, 0, 40),
            ("KingAir-C90B/C90B_CTL32.obj", True, False, "native", 16, 0, 0, 0, 1),
            ("Baron-B58/B58_cabin.obj", True, False, "native", 4, 0, 1, 0, 0),
            ("Baron-B58/B58_panelback.obj", True, True, "native", 1, 0, 0, 0, 4),
            # SF-50 layer verified against the real files (no
            # GLOBAL_cockpit_lit, no ATTR_cockpit*, no manipulators,
            # texture fuse.png): aircraft for all three.
            ("SF-50/gear.obj", True, False, "native", 32, 0, 0, 0, 0),
            ("SF-50/fuse.obj", True, False, "native", 9, 0, 0, 0, 1),
            ("SF-50/wing.obj", True, False, "native", 6, 8, 0, 0, 3),
        ]
        for rel, rig, cockpit, pose, keyed, vis, lights, manips, levels in cases:
            path = _real_model_path(*rel.split("/"))
            if path is None:
                self.skipTest(f"model not available: {rel}")
            _, detected = _detect_file(path)
            with self.subTest(file=rel):
                self.assertEqual(detected.rig, rig)
                self.assertEqual(detected.cockpit, cockpit)
                self.assertEqual(detected.pose, pose)
                self.assertEqual(detected.keyed_nodes, keyed)
                self.assertEqual(detected.visibility_rules, vis)
                self.assertEqual(detected.lights, lights)
                self.assertEqual(detected.manipulators, manips)
                self.assertEqual(detected.light_levels, levels)

    def test_synthetic_manip_and_light_files(self):
        for rel, cockpit in (("manip.obj", True), ("vlight.obj", False),
                             ("custom_lights.obj", False)):
            path = os.path.join(ROOT, "test", "synthetic", rel)
            _, detected = _detect_file(path)
            with self.subTest(file=rel):
                self.assertTrue(detected.rig)
                self.assertEqual(detected.cockpit, cockpit)
                self.assertEqual(detected.pose, "native")
        _, manip = _detect_file(os.path.join(ROOT, "test", "synthetic", "manip.obj"))
        self.assertEqual(manip.manipulators, 7)
        self.assertEqual(manip.keyed_nodes, 6)

    def test_gear_warns_about_native_pose_and_global_cockpit_lit(self):
        path = _real_model_path("Cessna-172SP", "gear.obj")
        if path is None:
            self.skipTest("Cessna gear.obj not available")
        parsed, detected = _detect_file(path)
        self.assertEqual(parsed.cockpit_sources, ["GLOBAL_cockpit_lit"])
        self.assertIn("cockpit layer from GLOBAL_cockpit_lit only",
                      detected.warnings)
        self.assertIn("native (dataref 0) pose, not the parked pose",
                      " ".join(detected.warnings))

    def test_cockpit_panel_warns_filename_only(self):
        path = _real_model_path("Cessna-172SP", "cockpit_panel.obj")
        if path is None:
            self.skipTest("cockpit_panel.obj not available")
        _, detected = _detect_file(path)
        self.assertIn("cockpit layer from filename only ('cockpit_panel')",
                      " ".join(detected.warnings))

    def test_acf_flags_are_the_tier_zero_cockpit_signal(self):
        # lights.obj has no cockpit signal of its own; slot flags 4109
        # (OUT) make it cockpit, flags 1161 leave it aircraft.
        path = _real_model_path("Cessna-172SP", "lights.obj")
        if path is None:
            self.skipTest("lights.obj not available")
        _, with_bits = _detect_file(path, acf_flags=4109)
        self.assertTrue(with_bits.cockpit)
        self.assertIn("ACF slot flags (cockpit OUT)", with_bits.signals[1])
        _, without_bits = _detect_file(path, acf_flags=1161)
        self.assertFalse(without_bits.cockpit)

    def test_static_only_anim_blocks_are_static_with_a_warning(self):
        # E1: ANIM_begin blocks whose outputs never change fold to static
        # nodes; raw ANIM_* presence alone must not force rig.
        text = HEADER
        text += vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
        text += "IDX10 0 1 2\n"
        text += ("ANIM_begin\nANIM_rotate_begin 1 0 0 sim/test/static\n"
                 "ANIM_rotate_key 0 10\nANIM_rotate_key 1 10\nANIM_rotate_end\n"
                 "TRIS 0 3\nANIM_end\n")
        with TempObj(text) as path:
            parsed, detected = _detect_file(path)
        self.assertFalse(detected.rig)
        self.assertEqual(detected.pose, "parked")
        self.assertEqual(parsed.keyframe_blocks, 1)
        self.assertIn("none animated", " ".join(detected.warnings))

    def test_hide_show_only_file_is_rig(self):
        # E6: visibility rules with no keyed transform still need a rig.
        text = HEADER
        text += vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
        text += "IDX10 0 1 2\n"
        text += ("ANIM_begin\nANIM_hide 0 0 sim/test/hidden\nTRIS 0 3\nANIM_end\n")
        with TempObj(text) as path:
            _, detected = _detect_file(path)
        self.assertTrue(detected.rig)
        self.assertEqual(detected.visibility_rules, 1)
        self.assertEqual(detected.pose, "native")

    def test_filename_only_cockpit_file(self):
        # E2: a cockpit-looking filename with no cockpit content still
        # gets the cockpit layer (wrong "cockpit" costs nothing; wrong
        # "aircraft" could drop manipulators), logged as weak.
        text = HEADER
        text += vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
        text += "IDX10 0 1 2\nTRIS 0 3\n"
        tmp = tempfile.mkdtemp(prefix="xp_detect_e2_")
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        path = os.path.join(tmp, "cockpit_thing.obj")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        _, detected = _detect_file(path)
        self.assertFalse(detected.rig)
        self.assertTrue(detected.cockpit)
        self.assertIn("cockpit layer from filename only ('cockpit_thing')",
                      " ".join(detected.warnings))

    def test_dataref_only_file_has_no_rig_saving_signal(self):
        # E5: keyed blocks but no triangles, lights or manipulators — the
        # detector reports rig content, but the importer still errors
        # (a rig with no meshes and no lights is not an import).
        text = HEADER
        text += ("ANIM_begin\nANIM_rotate_begin 1 0 0 sim/test/only\n"
                 "ANIM_rotate_key 0 0\nANIM_rotate_key 1 45\nANIM_rotate_end\n"
                 "ANIM_end\n")
        with TempObj(text) as path:
            parsed, detected = _detect_file(path)
        self.assertEqual(parsed.emitted_triangles, 0)
        self.assertTrue(detected.rig)
        self.assertEqual(detected.keyed_nodes, 1)

    def test_unattached_loop_is_a_warning_not_a_rig_signal(self):
        # E7: a loop with no block to attach to does not force rig.
        text = HEADER
        text += vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
        text += "IDX10 0 1 2\nANIM_keyframe_loop 2\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed, detected = _detect_file(path)
        self.assertFalse(detected.rig)
        self.assertEqual(parsed.loop_lines_unattached, 1)
        self.assertIn("could not be attached", " ".join(detected.warnings))


class AttrState011Tests(unittest.TestCase):
    """0.11.0 material/file-state directives (A2–A9, A11): hard, poly_os,
    shadow, draped, layer_group, TILTED, COCKPIT_REGION, shade, and
    ATTR_light_level_reset (A1: verify + test only, no code)."""


    def _parse_lines(self, lines, **kwargs):
        text = HEADER + vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0) + "IDX10 0 1 2\n"
        with TempObj(text + lines + "TRIS 0 3\n") as path:
            return parse_xplane_obj(path, **kwargs)

    def test_hard_surface_and_deck(self):
        parsed = self._parse_lines("ATTR_hard concrete\n")
        spec = parsed.material_specs[0]
        self.assertEqual(spec.hard_surface, "concrete")
        self.assertFalse(spec.hard_deck)
        # Bare ATTR_hard_deck is a smooth surface with the deck flag.
        parsed = self._parse_lines("ATTR_hard_deck\n")
        spec = parsed.material_specs[0]
        self.assertEqual(spec.hard_surface, "smooth")
        self.assertTrue(spec.hard_deck)

    def test_no_hard_resets(self):
        parsed = self._parse_lines("ATTR_hard asphalt\nATTR_no_hard\n")
        spec = parsed.material_specs[0]
        self.assertIsNone(spec.hard_surface)
        self.assertFalse(spec.hard_deck)

    def test_bare_attr_hard_is_smooth_with_warning(self):
        parsed = self._parse_lines("ATTR_hard\n")
        self.assertEqual(parsed.material_specs[0].hard_surface, "smooth")
        self.assertTrue(any("bare ATTR_hard" in w for w in parsed.warnings))

    def test_bare_hard_deck_keeps_current_surface(self):
        # 0.11.0 correction to DESIGN-0.11 A2: ATTR_hard_deck is a flag,
        # not a surface setter — a bare deck after a named hard keeps
        # the surface (an asphalt deck, not a smooth one).
        parsed = self._parse_lines("ATTR_hard asphalt\nATTR_hard_deck\n")
        spec = parsed.material_specs[0]
        self.assertEqual(spec.hard_surface, "asphalt")
        self.assertTrue(spec.hard_deck)

    def test_bare_hard_deck_with_no_surface_is_smooth(self):
        parsed = self._parse_lines("ATTR_hard_deck\n")
        spec = parsed.material_specs[0]
        self.assertEqual(spec.hard_surface, "smooth")
        self.assertTrue(spec.hard_deck)

    def test_hard_deck_with_surface(self):
        parsed = self._parse_lines("ATTR_hard_deck asphalt\n")
        spec = parsed.material_specs[0]
        self.assertEqual(spec.hard_surface, "asphalt")
        self.assertTrue(spec.hard_deck)

    def test_global_no_shadow_clears_all_batches(self):
        # 0.11.0 (T5): GLOBAL_no_shadow (written by XP2B for an
        # all-no-shadow scenery file) means no batch casts a shadow.
        parsed = self._parse_lines(
            "ATTR_shadow\nGLOBAL_no_shadow\n")
        self.assertFalse(parsed.material_specs[0].shadow_local)

    def test_unknown_hard_surface_warns_and_keeps_none(self):
        parsed = self._parse_lines("ATTR_hard cheese\n")
        self.assertIsNone(parsed.material_specs[0].hard_surface)
        self.assertTrue(any("unknown hard surface" in w
                            for w in parsed.warnings))

    def test_poly_os_parsed(self):
        parsed = self._parse_lines("ATTR_poly_os 2\n")
        self.assertEqual(parsed.material_specs[0].poly_os, 2)

    def test_poly_os_negative_warns_and_keeps_previous(self):
        parsed = self._parse_lines("ATTR_poly_os 2\nATTR_poly_os -1\n")
        self.assertEqual(parsed.material_specs[0].poly_os, 2)
        self.assertTrue(any("ATTR_poly_os" in w for w in parsed.warnings))

    def test_no_shadow_and_shadow(self):
        parsed = self._parse_lines("ATTR_no_shadow\n")
        self.assertFalse(parsed.material_specs[0].shadow_local)
        parsed = self._parse_lines("ATTR_no_shadow\nATTR_shadow\n")
        self.assertTrue(parsed.material_specs[0].shadow_local)

    def test_draped_and_no_draped(self):
        parsed = self._parse_lines("ATTR_draped\n")
        self.assertTrue(parsed.material_specs[0].draped)
        parsed = self._parse_lines("ATTR_draped\nATTR_no_draped\n")
        self.assertFalse(parsed.material_specs[0].draped)

    def test_layer_group_known_and_offset(self):
        parsed = self._parse_lines("ATTR_layer_group terrain -2\n")
        self.assertEqual(parsed.layer_group, ("terrain", -2))

    def test_layer_group_draped(self):
        parsed = self._parse_lines("ATTR_layer_group_draped objects 1\n")
        self.assertEqual(parsed.layer_group_draped, ("objects", 1))

    def test_layer_group_unknown_warns_and_ignored(self):
        parsed = self._parse_lines("ATTR_layer_group nowhere 0\n")
        self.assertIsNone(parsed.layer_group)
        self.assertTrue(any("unknown layer group" in w
                            for w in parsed.warnings))

    def test_layer_group_offset_clamped(self):
        parsed = self._parse_lines("ATTR_layer_group terrain 9\n")
        self.assertEqual(parsed.layer_group, ("terrain", 5))
        self.assertTrue(any("clamped" in w for w in parsed.warnings))

    def test_tilted(self):
        parsed = self._parse_lines("TILTED\n")
        self.assertTrue(parsed.tilted)

    def test_cockpit_region_parsed(self):
        parsed = self._parse_lines("COCKPIT_REGION 100 200 300 400\n")
        self.assertEqual(parsed.cockpit_regions, [(100, 200, 300, 400)])

    def test_cockpit_region_fifth_dropped_with_warning(self):
        lines = "".join(
            f"COCKPIT_REGION {n} 0 {n + 10} 10\n" for n in range(5))
        parsed = self._parse_lines(lines)
        self.assertEqual(len(parsed.cockpit_regions), 4)
        self.assertTrue(any("5th COCKPIT_REGION" in w or "more than 4" in w
                            for w in parsed.warnings))

    def test_cockpit_region_left_clamped(self):
        parsed = self._parse_lines("COCKPIT_REGION -5 0 100 100\n")
        self.assertEqual(parsed.cockpit_regions[0][0], 0)
        self.assertTrue(any("clamped" in w for w in parsed.warnings))

    def test_shade_flat_and_smooth(self):
        parsed = self._parse_lines("ATTR_shade_flat\n")
        self.assertEqual(parsed.material_specs[0].shade, "flat")
        parsed = self._parse_lines("ATTR_shade_flat\nATTR_shade_smooth\n")
        self.assertEqual(parsed.material_specs[0].shade, "smooth")

    def test_light_level_reset_is_known_and_clears_level(self):
        # A1 (verify + test only): the directive is parsed, clears the
        # active level, and produces no "unknown directive" warning.
        lines = ("ATTR_light_level 0 1 sim/test/level\nTRIS 0 3\n"
                 "ATTR_light_level_reset\nTRIS 0 3\n")
        parsed = self._parse_lines(lines)
        self.assertEqual(list(parsed.light_level_tri), [0, -1, -1])
        self.assertFalse(any("light_level_reset" in w
                             for w in parsed.warnings))

    def test_solid_camera_splits_material_specs(self):
        # A9: two otherwise-identical batches differing only in
        # ATTR_solid_camera must be distinct specs (the rig buckets
        # split on them).
        lines = "TRIS 0 3\nATTR_solid_camera\nTRIS 0 3\n"
        parsed = self._parse_lines(lines)
        self.assertEqual(len(parsed.material_specs), 2)
        self.assertFalse(parsed.material_specs[0].solid_camera)
        self.assertTrue(parsed.material_specs[1].solid_camera)

    def test_new_directives_produce_no_unknown_warning(self):
        lines = ("ATTR_hard concrete\nATTR_poly_os 1\nATTR_no_shadow\n"
                 "ATTR_draped\nATTR_layer_group terrain 0\nTILTED\n"
                 "COCKPIT_REGION 0 0 512 512\nATTR_shade_flat\n"
                 "ATTR_light_level_reset\n")
        parsed = self._parse_lines(lines)
        self.assertFalse(any("unknown" in w.lower()
                             for w in parsed.warnings))


class RetryHiddenTests(unittest.TestCase):
    """0.11.0 A12: should_retry_hidden — rule 1 only, on TOTAL hidden
    (skipped + already-emitted hidden)."""

    def test_plain_c172_cockpit_numbers_fire(self):
        # 4 visible + 6,556 total hidden (the real plain C172SP
        # cockpit in the validation set: 6,536 already-emitted hidden
        # + 20 skipped).
        from xplane_obj_importer.parser import should_retry_hidden
        self.assertTrue(should_retry_hidden(4, 6556))

    def test_legitimate_cockpits_do_not_fire(self):
        from xplane_obj_importer.parser import should_retry_hidden
        # B738/B747/MD-80 cockpits: hundreds of visible + 7-11k hidden.
        self.assertFalse(should_retry_hidden(300, 7000))
        self.assertFalse(should_retry_hidden(1000, 11000))

    def test_boundaries(self):
        from xplane_obj_importer.parser import should_retry_hidden
        self.assertTrue(should_retry_hidden(99, 1000))   # 1000 > 990
        self.assertFalse(should_retry_hidden(100, 2000))  # visible not <100
        self.assertFalse(should_retry_hidden(4, 40))      # skipped not >100
        self.assertFalse(should_retry_hidden(4, 100))     # skipped not >100
        self.assertFalse(should_retry_hidden(50, 500))    # 500 == 10x, not >


class StaticOrientationTests(unittest.TestCase):
    """0.11.0 A13: static-rotate chain recognition for lights."""

    def _obj_with_static_rotate_light(self, extra=""):
        # Outer static rotate (90 deg about Z, no keys) holds the light;
        # the triangle batch sits in an inner static-translated child so
        # the rotate node itself owns no triangles (tri_count == 0).
        lines = (
            "ANIM_begin\n"
            "ANIM_rotate 0 0 1 90\n"
            "ANIM_begin\n"
            "ANIM_trans 1 0 0 1 0 0 0 0 none\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
            "LIGHT_PARAM airplane_nav_left_size 0 0 0 0.5 0.4\n"
            + extra +
            "ANIM_end\n"
        )
        text = (HEADER + vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
                + "IDX10 0 1 2\n" + lines)
        with TempObj(text) as path:
            return parse_xplane_obj(path, collect_animations=True)

    def test_single_light_static_rotate_gets_orientation(self):
        parsed = self._obj_with_static_rotate_light()
        self.assertEqual(len(parsed.lights), 1)
        orient = parsed.lights[0].static_orientation
        self.assertIsNotNone(orient)
        self.assertEqual(len(orient), 16)
        # A 90-degree rotation about Z, converted to Blender space:
        # not the identity, and a proper rotation (orthonormal, det +1).
        self.assertNotEqual(orient, tuple(
            1.0 if i in (0, 5, 10, 15) else 0.0 for i in range(16)))
        rows = [orient[i * 4:i * 4 + 3] for i in range(3)]
        for row in rows:
            self.assertAlmostEqual(sum(c * c for c in row), 1.0, places=6)
        det = (rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
               - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
               + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0]))
        self.assertAlmostEqual(det, 1.0, places=6)

    def test_two_lights_sharing_chain_gets_none(self):
        parsed = self._obj_with_static_rotate_light(
            "LIGHT_PARAM airplane_nav_right_size 1 0 0 0.5 0.4\n")
        self.assertEqual(len(parsed.lights), 2)
        self.assertTrue(all(l.static_orientation is None
                            for l in parsed.lights))

    def test_translation_in_chain_gets_none(self):
        # A constant translate + rotate in one block: two static nodes;
        # the chain carries a translation, so it stays a real node.
        lines = (
            "ANIM_begin\n"
            "ANIM_trans 1 2 3 1 2 3 0 0 none\n"
            "ANIM_rotate 0 0 1 90\n"
            "ANIM_begin\n"
            "ANIM_trans 1 0 0 1 0 0 0 0 none\n"
            "TRIS 0 3\n"
            "ANIM_end\n"
            "LIGHT_PARAM airplane_nav_left_size 0 0 0 0.5 0.4\n"
            "ANIM_end\n"
        )
        text = (HEADER + vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
                + "IDX10 0 1 2\n" + lines)
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertIsNone(parsed.lights[0].static_orientation)

    def test_triangles_directly_in_rotate_node_get_none(self):
        # The batch sits directly under the rotate node (tri_count 1):
        # orientation, not an aim — the node stays real.
        lines = (
            "ANIM_begin\n"
            "ANIM_rotate 0 0 1 90\n"
            "TRIS 0 3\n"
            "LIGHT_PARAM airplane_nav_left_size 0 0 0 0.5 0.4\n"
            "ANIM_end\n"
        )
        text = (HEADER + vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
                + "IDX10 0 1 2\n" + lines)
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertIsNone(parsed.lights[0].static_orientation)

    def test_no_rotation_in_chain_gets_none(self):
        # Static translate only (no rotate): nothing to fold.
        lines = (
            "ANIM_begin\n"
            "ANIM_trans 1 0 0 1 0 0 0 0 none\n"
            "TRIS 0 3\n"
            "LIGHT_PARAM airplane_nav_left_size 0 0 0 0.5 0.4\n"
            "ANIM_end\n"
        )
        text = (HEADER + vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
                + "IDX10 0 1 2\n" + lines)
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path, collect_animations=True)
        self.assertIsNone(parsed.lights[0].static_orientation)



# ---------------------------------------------------------------------------
# 0.12.0 tests (DESIGN-0.12 §13.2): LODs, lines, landing gear, decals,
# weather, luminance, texture-map 3-slot fix, cockpit-device params,
# LOAD_CENTER, slope/tint.  Naming: *012Tests (parser), test_012_* (Blender).
# ---------------------------------------------------------------------------

def _one_tri_012(extra_before="", extra_after=""):
    text = HEADER
    text += "POINT_COUNTS 3 0 0 3\n"
    text += extra_before
    text += vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
    text += "IDX10 0 1 2\n"
    text += extra_after
    text += "TRIS 0 3\n"
    return text


class Lod012Tests(unittest.TestCase):
    def test_selective_lods_recorded_with_ranges_and_tri_tags(self):
        text = HEADER
        text += vt(0, 0, 0) + vt(0, 1, 0) + vt(0, 0, 1)
        text += vt(1, 0, 0) + vt(1, 1, 0) + vt(1, 0, 1)
        text += "IDX10 0 1 2 3 4 5\n"
        text += "ATTR_LOD 0 100\nTRIS 0 3\n"
        text += "ATTR_LOD 100 500\nTRIS 3 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual([(l.near, l.far) for l in parsed.lods],
                         [(0, 100), (100, 500)])
        self.assertEqual(parsed.emitted_triangles, 2)
        self.assertEqual(list(parsed.lod_tri), [0, 1])
        self.assertEqual(parsed.skipped_lod_triangles, 0)

    def test_additive_lods_all_near_zero(self):
        text = HEADER
        text += vt(0, 0, 0) + vt(0, 1, 0) + vt(0, 0, 1)
        text += "IDX10 0 1 2\n"
        text += "ATTR_LOD 0 100\nTRIS 0 3\nATTR_LOD 0 500\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.lods), 2)
        self.assertEqual(list(parsed.lod_tri), [0, 1])
        self.assertEqual(parsed.warnings, [])

    def test_five_lods_warns_and_skips_the_fifth(self):
        text = HEADER
        text += vt(0, 0, 0) + vt(0, 1, 0) + vt(0, 0, 1)
        text += "IDX10 0 1 2\n"
        for near, far in ((0, 100), (100, 200), (200, 300), (300, 400),
                          (400, 500)):
            text += f"ATTR_LOD {near} {far}\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.lods), 4)
        self.assertEqual(parsed.lods_skipped, 1)
        self.assertEqual(parsed.emitted_triangles, 4)
        self.assertEqual(parsed.skipped_lod_triangles, 1)
        self.assertTrue(any("LOD 5" in w for w in parsed.warnings))

    def test_non_integer_lod_ranges_round_with_warning(self):
        text = _one_tri_012("ATTR_LOD 0 100.6\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual([(l.near, l.far) for l in parsed.lods], [(0, 101)])
        self.assertTrue(any("non-integer" in w for w in parsed.warnings))

    def test_lod_draped_recorded(self):
        text = _one_tri_012("ATTR_LOD 0 100\nATTR_LOD_draped 250\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.lod_draped, 250.0)
        self.assertEqual(parsed.unknown_commands, {})

    def test_selective_gap_warns(self):
        text = HEADER
        text += vt(0, 0, 0) + vt(0, 1, 0) + vt(0, 0, 1)
        text += "IDX10 0 1 2\n"
        text += "ATTR_LOD 0 100\nTRIS 0 3\nATTR_LOD 200 500\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertTrue(any("do not meet" in w for w in parsed.warnings))

    def test_hard_surface_in_secondary_lod_warns(self):
        text = HEADER
        text += vt(0, 0, 0) + vt(0, 1, 0) + vt(0, 0, 1)
        text += "IDX10 0 1 2\n"
        text += "ATTR_LOD 0 100\nTRIS 0 3\n"
        text += "ATTR_LOD 100 500\nATTR_hard concrete\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertTrue(any("hard-surface" in w for w in parsed.warnings))


class Line012Tests(unittest.TestCase):
    def test_vline_and_lines_stored(self):
        text = HEADER
        text += "VLINE 0 0 0 1 0 0\nVLINE 1 0 0 0 1 0\n"
        text += "VLINE 1 1 0 0 0 1\nVLINE 0 1 0 1 1 1\n"
        text += vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
        text += "IDX10 0 1 2 3 0 1 2 3\n"
        text += "LINES 3 4\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        # VLINE positions are Blender-space (x, -z, y); all z=0 here.
        self.assertEqual(len(parsed.line_vertices), 4)
        self.assertEqual(parsed.line_vertices[0], (0.0, 0.0, 0.0, 1.0, 0.0, 0.0))
        self.assertEqual(parsed.line_vertices[2], (1.0, 0.0, 1.0, 0.0, 0.0, 1.0))
        self.assertEqual(len(parsed.line_commands), 1)
        cmd = parsed.line_commands[0]
        self.assertEqual((cmd.offset, cmd.count), (3, 4))
        self.assertEqual(parsed.emitted_triangles, 1)
        self.assertEqual(parsed.unknown_commands, {})
        self.assertEqual(parsed.ignored_commands.get("LINES", 0), 0)

    def test_lines_odd_count_warns_and_drops_trailing_index(self):
        text = HEADER + "VLINE 0 0 0 1 0 0\nVLINE 1 0 0 0 1 0\nVLINE 0 1 0 0 0 1\n"
        text += "IDX10 0 1 2\nLINES 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.line_commands[0].count, 2)
        self.assertTrue(any("multiple of 2" in w for w in parsed.warnings))

    def test_lines_carry_lod_and_material(self):
        text = HEADER
        text += "VLINE 0 0 0 1 0 0\nVLINE 1 0 0 0 1 0\n"
        text += "IDX10 0 1\n"
        text += "ATTR_LOD 0 100\nLINES 0 2\n"
        text += "ATTR_LOD 100 500\nATTR_diffuse_rgb 0.5 0.5 0.5\nLINES 0 2\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual([c.lod for c in parsed.line_commands], [0, 1])
        self.assertNotEqual(parsed.line_commands[0].mat_index,
                            parsed.line_commands[1].mat_index)


class LandingGear012Tests(unittest.TestCase):
    def test_landing_gear_recorded(self):
        text = HEADER
        text += "ATTR_landing_gear 0.5 0.25 -1.2 0 0 0 0 0\n"
        text += "ATTR_landing_gear -0.5 0.25 -1.2 0 0 0 1 2\n"
        text += vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
        text += "IDX10 0 1 2\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.landing_gears), 2)
        gear = parsed.landing_gears[1]
        self.assertEqual((gear.gear_index, gear.wheel_index), (1, 2))
        self.assertEqual(gear.position, (-0.5, 0.25, -1.2))
        self.assertEqual(gear.direction, (0.0, 0.0, 0.0))
        self.assertEqual(parsed.unknown_commands, {})
        self.assertEqual(parsed.ignored_commands.get("ATTR_landing_gear", 0), 0)

    def test_malformed_landing_gear_warns(self):
        text = _one_tri_012("ATTR_landing_gear 1 2 3\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.landing_gears, [])
        self.assertTrue(any("ATTR_landing_gear" in w for w in parsed.warnings))


class Decal012Tests(unittest.TestCase):
    def test_decal_lib_recorded(self):
        text = _one_tri_012(
            "DECAL_LIB lib/my_decals.dcl\nDECAL_LIB lib/other.dcl\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.decal_libs,
                         ["lib/my_decals.dcl", "lib/other.dcl"])
        self.assertEqual(parsed.unknown_commands, {})
        self.assertEqual(parsed.ignored_commands.get("DECAL_LIB", 0), 0)

    def test_third_decal_lib_warns_and_is_dropped(self):
        text = _one_tri_012(
            "DECAL_LIB a.dcl\nDECAL_LIB b.dcl\nDECAL_LIB c.dcl\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.decal_libs), 2)
        self.assertTrue(any("more than 2" in w for w in parsed.warnings))

    def test_inline_decal_params_warned_and_kept_verbatim_only(self):
        text = _one_tri_012(
            "DECAL_PARAMS 1 0 0 1 0 0 0 1 1 0 0 0\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.decal_verbatim_lines), 1)
        self.assertTrue(any("inspection data only" in w
                            for w in parsed.warnings))


class Weather012Tests(unittest.TestCase):
    def test_rain_thermal_wiper_recorded(self):
        text = HEADER
        text += ("RAIN_scale 0.5\nRAIN_friction sim/test/friction\n"
                 "THERMAL_texture therm.png\n"
                 "THERMAL_source sim/test/temp sim/test/toggle\n"
                 "THERMAL_source2 sim/test/heat sim/test/onoff\n"
                 "WIPER_texture wiper.png\n"
                 "WIPER_param sim/test/wiper 0.1 0.9 0.01\n")
        text += vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
        text += "IDX10 0 1 2\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.rain_scale, 0.5)
        self.assertEqual(parsed.rain_friction, "sim/test/friction")
        self.assertEqual(parsed.thermal_texture, "therm.png")
        self.assertEqual(parsed.thermal_sources,
                         [("sim/test/temp", "sim/test/toggle")])
        self.assertEqual(parsed.thermal_sources2,
                         [("sim/test/heat", "sim/test/onoff")])
        self.assertEqual(parsed.wiper_texture, "wiper.png")
        self.assertEqual(parsed.wipers,
                         [("sim/test/wiper", 0.1, 0.9, 0.01)])
        self.assertEqual(parsed.unknown_commands, {})

    def test_more_than_four_wipers_dropped(self):
        text = HEADER
        for i in range(5):
            text += f"WIPER_param sim/test/w{i} 0 1 0.01\n"
        text += vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
        text += "IDX10 0 1 2\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.wipers), 4)
        self.assertTrue(any("more than 4" in w for w in parsed.warnings))

    def test_thermal_source2_indexed_form(self):
        # XP2B writes the 12.1 form with an explicit 0-based index
        # (xplane_header.py:529-536) — a re-export must re-parse to
        # the same (heat, on/off) pair as the 2-token spec form.
        text = HEADER
        text += ("THERMAL_source2 0 sim/test/heat1 sim/test/onoff1\n"
                 "THERMAL_source2 1 sim/test/heat2 sim/test/onoff2\n")
        text += vt(0, 0, 0) + vt(0, 0, 1) + vt(0, 1, 0)
        text += "IDX10 0 1 2\nTRIS 0 3\n"
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.thermal_sources2,
                         [("sim/test/heat1", "sim/test/onoff1"),
                          ("sim/test/heat2", "sim/test/onoff2")])


class Luminance012Tests(unittest.TestCase):
    def test_global_luminance_and_typo_spelling(self):
        for spelling in ("GLOBAL_luminance", "GLOBAL_luminence"):
            text = _one_tri_012(f"{spelling} 4000\n")
            with TempObj(text) as path:
                parsed = parse_xplane_obj(path)
            self.assertEqual(parsed.global_luminance, 4000)

    def test_global_luminance_clamped_at_65530(self):
        text = _one_tri_012("GLOBAL_luminance 70000\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.global_luminance, 65530)
        self.assertTrue(any("clamped" in w for w in parsed.warnings))

    def test_photometric_light_level_fourth_token(self):
        text = _one_tri_012(
            "ATTR_light_level 0 1 sim/test 2500\n", "ATTR_light_level_reset\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(len(parsed.light_levels), 1)
        self.assertEqual(parsed.light_levels[0].brightness, 2500.0)

    def test_cockpit_trailing_luminance(self):
        text = _one_tri_012("ATTR_cockpit 3000\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.material_specs[0].cockpit_luminance, 3000)
        text = _one_tri_012("ATTR_cockpit_region 1 2500\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.material_specs[0].cockpit_region, 1)
        self.assertEqual(parsed.material_specs[0].cockpit_luminance, 2500)


class TextureMap012Tests(unittest.TestCase):
    def test_three_slots_are_separate(self):
        text = _one_tri_012(
            "TEXTURE_MAP normal n.png\n"
            "TEXTURE_MAP material_gloss mg.png\n"
            "TEXTURE_MAP gloss g.png\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        spec = parsed.material_specs[0]
        self.assertEqual(spec.map_normal_texture, "n.png")
        self.assertEqual(spec.material_gloss_texture, "mg.png")
        self.assertEqual(spec.gloss_texture, "g.png")
        self.assertIsNone(spec.normal_texture)

    def test_texture_normal_plus_map_conflict_warns(self):
        text = _one_tri_012(
            "TEXTURE_NORMAL n.png\nTEXTURE_MAP normal n2.png\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertTrue(parsed.has_texture_normal)
        self.assertTrue(parsed.has_texture_map)
        self.assertTrue(any("prefers TEXTURE_MAP" in w
                            for w in parsed.warnings))


class CockpitDevice012Tests(unittest.TestCase):
    def test_cockpit_device_params_stored(self):
        text = _one_tri_012("ATTR_cockpit_device G1000_PFD1 3 1 1\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        spec = parsed.material_specs[0]
        self.assertEqual(spec.cockpit_device, ("G1000_PFD1", 3, 1, True, None))
        self.assertEqual(parsed.cockpit_device_lines, 1)

    def test_cockpit_device_with_luminance(self):
        text = _one_tri_012(
            "ATTR_cockpit_device G1000_MFD 1 0 0 4500\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        spec = parsed.material_specs[0]
        self.assertEqual(spec.cockpit_device,
                         ("G1000_MFD", 1, 0, False, 4500))
        self.assertEqual(spec.cockpit_luminance, 4500)

    def test_hud_glass_state(self):
        text = _one_tri_012("ATTR_hud_glass\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertTrue(parsed.material_specs[0].hud_glass)
        text = _one_tri_012("ATTR_hud_glass\nATTR_hud_reset\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        # The reset is state: the single batch is emitted after the
        # reset, so its spec is not HUD glass.
        self.assertFalse(parsed.material_specs[0].hud_glass)

    def test_cockpit_hud_state(self):
        # 0.14.1 (FIX-B): legacy ATTR_cockpit_hud (the F-14's HUD
        # quad) is parsed into the batch spec instead of landing in
        # unknown_commands, so the importer can carry it to the
        # export (P13 patch hook).
        text = _one_tri_012("ATTR_cockpit_hud\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertTrue(parsed.material_specs[0].cockpit_hud)
        self.assertEqual(dict(parsed.unknown_commands), {})
        text = _one_tri_012("")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertFalse(parsed.material_specs[0].cockpit_hud)


class LoadCenter012Tests(unittest.TestCase):
    def test_load_center_four_token_form(self):
        text = _one_tri_012("LOAD_CENTER 42.70321 -72.34234 4000 1024\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.load_center,
                         (42.70321, -72.34234, 4000.0, 1024.0))
        self.assertIsNone(parsed.load_center_raw)
        self.assertEqual(parsed.unknown_commands, {})

    def test_load_center_raw_fallback(self):
        text = _one_tri_012("LOAD_CENTER 42.7 -72.3\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertIsNone(parsed.load_center)
        self.assertEqual(parsed.load_center_raw, "42.7 -72.3")
        self.assertTrue(any("verbatim" in w for w in parsed.warnings))


class SlopeTint012Tests(unittest.TestCase):
    def test_slope_limit_and_require(self):
        text = _one_tri_012(
            "SLOPE_LIMIT -5 10 -3 3\nREQUIRE_WET\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.slope_limit, (-5.0, 10.0, -3.0, 3.0))
        self.assertEqual(parsed.require_surface, "wet")
        self.assertEqual(parsed.unknown_commands, {})

    def test_global_tint(self):
        text = _one_tri_012("GLOBAL_tint 0.2 0.4\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.global_tint, (0.2, 0.4))

    def test_smoke_is_counted_warned_and_dropped(self):
        text = _one_tri_012("smoke_black 0.5 1.0\nsmoke_white 0.2 0.8\n")
        with TempObj(text) as path:
            parsed = parse_xplane_obj(path)
        self.assertEqual(parsed.smoke_lines, 2)
        self.assertEqual(parsed.unknown_commands, {})
        self.assertTrue(any("inoperative since X-Plane 12.1.0" in w
                            for w in parsed.warnings))


if __name__ == "__main__":
    unittest.main()
