"""Blender side of the X-Plane OBJ8 importer (Blender 3.6-4.5)."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
import json
import math
import os
import re
import shutil
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import bpy
from bpy.props import BoolProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ImportHelper
from bpy.types import Operator
from mathutils import Euler, Matrix, Quaternion, Vector

try:
    import numpy as _np
except Exception:  # numpy is bundled with Blender; plain CPython may lack it
    _np = None

from . import compat

# 0.8.1: numpy fast paths (mesh weld, split normals) use this threshold;
# below it the pure-Python path is cheaper.  Tests patch it to force
# either path and compare both.
# 0.11.0 (SPEED-AUDIT H4): lowered 512 -> 0 — the per-bucket weld
# experiment showed numpy wins at every size (C90B 101 buckets: 0.124 s
# numpy vs 0.249 s pure-Python, identical digest); never switch small
# buckets to the pure path.
_NUMPY_MIN_TRIS = 0

from .parser import (
    ACF_COCKPIT_BITS,
    ACF_FLAG_PREFILL,
    ACF_FLAG_WRECKAGE,
    IDENTITY,
    AcfSlot,
    MaterialSpec,
    ParsedObj,
    XPlaneObjError,
    _detect_import_settings,
    _keys_value_at,
    _rest_dataref_value,
    acf_offset_matrix,
    hidden_triangle_warning,
    mat_inverse_rigid,
    mat_mul,
    mat_rotation,
    mat_to_blender,
    normalize_texture_path,
    parse_acf,
    parse_xplane_obj,
    should_retry_hidden,
    strip_photometric_suffixes,
    xp_to_blender_vec,
)


# ---------------------------------------------------------------------------
# Texture path resolution
# ---------------------------------------------------------------------------

class TextureResolver:
    """Resolve X-Plane texture paths relative to the OBJ file.

    X-Plane runs on Windows and uses case-insensitive lookups even for files
    authored on macOS/Linux.  The resolver mirrors that behaviour and caches
    directory listings, which matters for aircraft with thousands of textures.
    """

    def __init__(self, base_dir: str):
        self.base_dir = os.path.abspath(base_dir)
        self._listings: Dict[str, Dict[str, str]] = {}

    def _listing(self, directory: str) -> Dict[str, str]:
        key = os.path.normcase(directory)
        listing = self._listings.get(key)
        if listing is None:
            listing = {}
            try:
                with os.scandir(directory) as it:
                    for entry in it:
                        listing[entry.name.lower()] = entry.name
            except OSError:
                pass
            self._listings[key] = listing
        return listing

    def _resolve_exact(self, norm: str) -> Optional[str]:
        # Fast path for the exact on-disk spelling.
        direct = os.path.normpath(os.path.join(self.base_dir, norm))
        if os.path.isfile(direct):
            return direct

        # Case-insensitive component-by-component walk.
        if os.path.isabs(norm) or (len(norm) > 1 and norm[1] == ":"):
            drive = os.path.splitdrive(norm)[0]
            cur = drive + os.sep
            parts = [p for p in norm[len(drive) + 1:].replace("\\", "/").split("/") if p]
        else:
            cur = self.base_dir
            parts = [p for p in norm.split("/") if p]
        for comp in parts:
            if comp in ("", "."):
                continue
            if comp == "..":
                cur = os.path.dirname(cur)
                continue
            real = self._listing(cur).get(comp.lower())
            if real is None:
                return None
            cur = os.path.join(cur, real)
        if os.path.isfile(cur):
            return cur
        return None

    def resolve(self, name: Optional[str]) -> Optional[str]:
        norm = normalize_texture_path(name or "")
        if not norm:
            return None
        found = self._resolve_exact(norm)
        if found:
            return found

        # Many X-Plane 11/12 packages reference "<name>.png" while shipping
        # only "<name>.dds" (or the other way around).  X-Plane substitutes
        # the available variant, so try the same stem with common extensions.
        stem, ext = os.path.splitext(norm)
        candidates = [stem] if not ext else []
        for alt in (".dds", ".png", ".tga", ".jpg", ".jpeg"):
            if ext.lower() != alt:
                candidates.append(stem + alt)
        for candidate in candidates:
            found = self._resolve_exact(candidate)
            if found:
                return found
        return None


# ---------------------------------------------------------------------------
# Material creation
# ---------------------------------------------------------------------------

def _input(node, *names):
    for name in names:
        sock = node.inputs.get(name)
        if sock is not None:
            return sock
    return None


def _srgb_image_node(nodes, image, label: str, location):
    node = nodes.new("ShaderNodeTexImage")
    node.image = image
    node.label = label
    node.location = location
    node.interpolation = "Linear"
    return node


def _configure_blending(mat, mode: str, cutoff: float = 0.5):
    """Configure alpha blending for EEVEE, avoiding depth-sorting artifacts.

    X-Plane's default is alpha blending and most OBJ8 files never write
    ``ATTR_no_blend`` even when their textures are fully opaque.  In Blender 4.1
    (EEVEE Legacy) ``blend_method='BLEND'`` draws the whole material in the
    transparent pass without writing depth, so far faces can show through near
    faces ("inside-out" look in Material Preview/Rendered).  Only real glass
    keeps blended transparency; alpha-tested and alpha-hashed modes write depth.
    Blender 4.2+ (EEVEE Next) uses ``surface_render_method`` instead.
    """
    is_blender_42 = compat.IS_42_PLUS
    if is_blender_42 and hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = "BLENDED" if mode == "glass" else "DITHERED"
        except Exception:
            pass
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = {"glass": "BLEND", "no_blend": "CLIP"}.get(mode, "HASHED")
        except Exception:
            pass
    if hasattr(mat, "shadow_method"):
        try:
            mat.shadow_method = {"glass": "HASHED", "no_blend": "CLIP"}.get(mode, "HASHED")
        except Exception:
            pass
    if hasattr(mat, "alpha_threshold"):
        try:
            mat.alpha_threshold = cutoff
        except Exception:
            pass
    if hasattr(mat, "use_transparency_overlap"):
        try:
            mat.use_transparency_overlap = bool(mode == "glass")
        except Exception:
            pass


def _make_material(spec: MaterialSpec, object_name: str, resolver: TextureResolver,
                   image_cache: Dict[str, bpy.types.Image], use_textures: bool,
                   missing_textures: set, load_failures: List[str]) -> bpy.types.Material:
    def load_image(tex: Optional[str], non_color: bool) -> Optional[bpy.types.Image]:
        if not use_textures or not tex:
            return None
        resolved = resolver.resolve(tex)
        if resolved is None:
            missing_textures.add(tex)
            return None
        key = os.path.normcase(resolved)
        image = image_cache.get(key)
        if image is None:
            try:
                image = bpy.data.images.load(resolved, check_existing=True)
            except Exception as exc:  # pragma: no cover - depends on image codecs
                load_failures.append(f"{tex}: {exc}")
                return None
            image_cache[key] = image
        if image.size[0] == 0 or image.size[1] == 0:
            load_failures.append(f"{tex}: image has no decodable pixels")
            return None
        try:
            image.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
        except Exception:
            pass
        return image

    # ---- name ------------------------------------------------------------
    if spec.is_dynamic_panel:
        base_name = "cockpit_panel"
        label_name = f"{object_name}_cockpit_panel"
    elif spec.base_texture:
        base_name = os.path.splitext(os.path.basename(spec.base_texture))[0]
        label_name = f"{object_name}_{base_name}"
    else:
        base_name = "untextured"
        label_name = f"{object_name}_untextured"
    if spec.cockpit_mode == "lit_only":
        label_name += "_lit_only"
    if spec.blend_mode == "glass":
        label_name += "_glass"
    elif spec.blend_mode == "no_blend":
        label_name += "_opaque"
    if spec.cull is False:
        label_name += "_twosided"
    mat = bpy.data.materials.new(label_name)
    mat.use_nodes = True
    mat.use_backface_culling = bool(spec.cull)
    mat["xplane_base_texture"] = spec.base_texture or ""
    mat["xplane_lit_texture"] = spec.lit_texture or ""
    mat["xplane_normal_texture"] = spec.normal_texture or ""
    mat["xplane_blend_mode"] = spec.blend_mode
    mat["xplane_cockpit_mode"] = spec.cockpit_mode or ""
    mat["xplane_dynamic_panel"] = spec.is_dynamic_panel

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    output = nodes.get("Material Output")
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        output = nodes.new("ShaderNodeOutputMaterial")
        links.new(bsdf.outputs[0], output.inputs["Surface"])

    base_color_in = _input(bsdf, "Base Color")
    alpha_in = _input(bsdf, "Alpha")
    roughness_in = _input(bsdf, "Roughness")
    metallic_in = _input(bsdf, "Metallic")
    normal_in = _input(bsdf, "Normal")
    emission_color_in = _input(bsdf, "Emission Color", "Emission")
    emission_strength_in = _input(bsdf, "Emission Strength")
    specular_in = _input(bsdf, "Specular IOR Level", "Specular")

    roughness = max(0.05, min(1.0, 1.0 - min(spec.shiny, 1.0)))
    if roughness_in is not None:
        roughness_in.default_value = roughness
    if metallic_in is not None:
        metallic_in.default_value = 0.0
    if specular_in is not None:
        spec_level = spec.specular if spec.specular > 0.0 else (0.5 if spec.blend_mode == "glass" else 0.0)
        specular_in.default_value = max(0.0, min(1.0, spec_level))

    diffuse = tuple(max(0.0, float(x)) for x in spec.diffuse)
    has_alpha_image = False

    if spec.is_dynamic_panel:
        # ATTR_cockpit / ATTR_cockpit_region use the live 2D/3D panel texture,
        # which does not exist in the OBJ file.  Keep the geometry usable with
        # a neutral material instead of showing a misleading aircraft texture.
        if base_color_in is not None:
            base_color_in.default_value = (0.45, 0.45, 0.45, 1.0)
        mat.diffuse_color = (0.45, 0.45, 0.45, 1.0)
    else:
        base_img = load_image(spec.base_texture, non_color=False)
        if base_color_in is not None:
            if base_img is not None:
                tex = _srgb_image_node(nodes, base_img, "X-Plane Albedo", (-760, 320))
                if any(abs(c - 1.0) > 1e-4 for c in diffuse):
                    # ShaderNodeMixRGB is deprecated since 4.0; ShaderNodeMix
                    # (RGBA) is the same multiply node — see compat.new_mix_rgb
                    # for why the sockets are looked up by identifier.
                    mix, mix_factor, mix_a, mix_b, mix_result = compat.new_mix_rgb(nodes)
                    mix.label = "ATTR_diffuse"
                    mix.location = (-420, 320)
                    mix_factor.default_value = 1.0
                    mix_b.default_value = (diffuse[0], diffuse[1], diffuse[2], 1.0)
                    links.new(tex.outputs["Color"], mix_a)
                    links.new(mix_result, base_color_in)
                else:
                    links.new(tex.outputs["Color"], base_color_in)
                has_alpha_image = True
                if alpha_in is not None:
                    if spec.blend_mode == "no_blend" and compat.IS_42_PLUS:
                        gt = nodes.new("ShaderNodeMath")
                        gt.operation = "GREATER_THAN"
                        gt.inputs[1].default_value = spec.alpha_cutoff
                        gt.location = (-420, -40)
                        links.new(tex.outputs["Alpha"], gt.inputs[0])
                        links.new(gt.outputs[0], alpha_in)
                    else:
                        links.new(tex.outputs["Alpha"], alpha_in)
            else:
                if spec.base_texture:
                    # Requested texture is missing: use a visible magenta-ish
                    # fallback so the problem is obvious in the viewport.
                    fallback = (0.8, 0.05, 0.6)
                    base_color_in.default_value = (fallback[0], fallback[1], fallback[2], 1.0)
                else:
                    # X-Plane shows a light grey proxy for an empty TEXTURE.
                    base_color_in.default_value = (
                        diffuse[0] * 0.8, diffuse[1] * 0.8, diffuse[2] * 0.8, 1.0
                    )

        view_col = diffuse
        if base_img is None and spec.base_texture:
            view_col = (0.8, 0.05, 0.6)
        elif base_img is None and not spec.base_texture:
            view_col = tuple(c * 0.8 for c in diffuse)
        # With a texture, keep the diffuse colour for solid shading previews.
        # (Reading base_img.pixels[0:4] used to load the whole image -- ~268 MB
        # for a 4K texture -- just to sample one arbitrary corner pixel.)
        mat.diffuse_color = (min(view_col[0], 1.0), min(view_col[1], 1.0), min(view_col[2], 1.0),
                             0.55 if spec.blend_mode == "glass" else 1.0)

        # Emission / LIT map.
        lit_img = None
        if spec.cockpit_mode != "lit_only":
            lit_img = load_image(spec.lit_texture, non_color=False)
        if emission_color_in is not None:
            if lit_img is not None:
                lit_tex = _srgb_image_node(nodes, lit_img, "X-Plane LIT / Emission", (-760, -260))
                links.new(lit_tex.outputs["Color"], emission_color_in)
                if emission_strength_in is not None:
                    emission_strength_in.default_value = 1.0
            elif any(abs(c) > 1e-5 for c in spec.emission):
                emission_color_in.default_value = (spec.emission[0], spec.emission[1], spec.emission[2], 1.0)
                if emission_strength_in is not None:
                    emission_strength_in.default_value = 1.0

        # Normal map (X-Plane tangent space matches Blender's OpenGL +Y).
        # 0.14.0 (DESIGN-nml.md): an X-Plane "normal map" is the whole
        # material packed into one texture, and the decode depends on the
        # mode.  Preview only: XPlane2Blender exports from its own layer
        # properties, never from this node tree (DESIGN-nml.md §6).
        #
        #   Mode A — plain TEXTURE_NORMAL (legacy): RGB is the complete
        #     normal vector, alpha is specular strength (0.13.0 wiring
        #     kept verbatim).
        #   Mode B — TEXTURE_NORMAL + NORMAL_METALNESS: R,G are the
        #     normal (Z rebuilt as 1.0), B is metalness, alpha is gloss.
        #   Mode C — TEXTURE_MAP normal (+ material_gloss / gloss):
        #     same Z rebuild; the split files carry metal/gloss.
        #   In modes B/C there is NO alpha -> Specular link: alpha is
        #     gloss there, not specular strength.
        def _z_rebuild(image_node):
            """R,G -> Combine (Blue = 1.0) -> Normal Map -> BSDF Normal.

            Returns (split, combine).  The Normal Map node renormalises,
            so Z = 1.0 is the standard tangent-space reconstruction
            (cpuwolf xpmesh.py:519-531).
            """
            split = nodes.new("ShaderNodeSeparateColor")
            split.mode = "RGB"
            split.label = "XP normal split"
            split.location = (-560, -760)
            combine = nodes.new("ShaderNodeCombineColor")
            combine.mode = "RGB"
            combine.label = "XP normal Z=1"
            combine.location = (-380, -760)
            combine.inputs["Blue"].default_value = 1.0
            links.new(image_node.outputs["Color"], split.inputs["Color"])
            links.new(split.outputs["Red"], combine.inputs["Red"])
            links.new(split.outputs["Green"], combine.inputs["Green"])
            nmap = nodes.new("ShaderNodeNormalMap")
            nmap.location = (-200, -760)
            nmap.inputs["Strength"].default_value = 1.0
            links.new(combine.outputs["Color"], nmap.inputs["Color"])
            links.new(nmap.outputs["Normal"], normal_in)
            return split, combine

        def _gloss_to_roughness(gloss_output, location):
            """1 - gloss -> BSDF Roughness (a linked socket ignores the
            uniform 1 - shiny default written above)."""
            gloss = nodes.new("ShaderNodeMath")
            gloss.operation = "SUBTRACT"
            gloss.label = "XP gloss -> roughness"
            gloss.location = location
            gloss.inputs[0].default_value = 1.0
            links.new(gloss_output, gloss.inputs[1])
            links.new(gloss.outputs[0], roughness_in)
            return gloss

        map_normal_tex = getattr(spec, "map_normal_texture", None)
        if map_normal_tex:
            # Mode C — TEXTURE_MAP wins over TEXTURE_NORMAL (existing
            # behaviour, 0.12.0 C4).
            normal_img = load_image(map_normal_tex, non_color=True)
            if normal_img is not None and normal_in is not None:
                mtex = _srgb_image_node(nodes, normal_img,
                                        "X-Plane Normal (R,G)", (-760, -760))
                _z_rebuild(mtex)
                material_gloss_tex = getattr(
                    spec, "material_gloss_texture", None)
                gloss_tex = getattr(spec, "gloss_texture", None)
                if material_gloss_tex:
                    # C1 — material_gloss file: R is metalness, G is gloss.
                    gimg = load_image(material_gloss_tex, non_color=True)
                    if gimg is not None:
                        gtex = _srgb_image_node(
                            nodes, gimg,
                            "X-Plane Material (R metal, G gloss)",
                            (-760, -1000))
                        gsplit = nodes.new("ShaderNodeSeparateColor")
                        gsplit.mode = "RGB"
                        gsplit.label = "XP material split"
                        gsplit.location = (-560, -1000)
                        links.new(gtex.outputs["Color"], gsplit.inputs["Color"])
                        if metallic_in is not None:
                            links.new(gsplit.outputs["Red"], metallic_in)
                        if roughness_in is not None:
                            _gloss_to_roughness(gsplit.outputs["Green"],
                                                (-380, -1000))
                elif gloss_tex:
                    # C2 — gloss file only: R is gloss, no metal channel.
                    gimg = load_image(gloss_tex, non_color=True)
                    if gimg is not None:
                        gtex = _srgb_image_node(
                            nodes, gimg, "X-Plane Gloss", (-760, -1000))
                        gsplit = nodes.new("ShaderNodeSeparateColor")
                        gsplit.mode = "RGB"
                        gsplit.label = "XP gloss split"
                        gsplit.location = (-560, -1000)
                        links.new(gtex.outputs["Color"], gsplit.inputs["Color"])
                        if roughness_in is not None:
                            _gloss_to_roughness(gsplit.outputs["Red"],
                                                (-380, -1000))
                # C0 — normal file only: nothing else to wire; Metallic
                # stays 0.0 and Roughness keeps the uniform default.
        elif spec.normal_texture and getattr(spec, "metalness", False):
            # Mode B — TEXTURE_NORMAL + NORMAL_METALNESS.
            normal_img = load_image(spec.normal_texture, non_color=True)
            if normal_img is not None and normal_in is not None:
                ntex = _srgb_image_node(nodes, normal_img,
                                        "X-Plane Normal / Specular",
                                        (-760, -760))
                split, _combine = _z_rebuild(ntex)
                if metallic_in is not None:
                    links.new(split.outputs["Blue"], metallic_in)
                # 0.14.0 (DESIGN-nml.md §5.5.1, mitigation (b)): the
                # gloss link needs a real alpha channel.  A 24-bit RGB
                # _NML reports Alpha = 1.0, which would read as
                # roughness 0.0 (mirror-glossy) — the wrong fallback
                # for a missing gloss channel — so an image with
                # depth 24 (no alpha) keeps the uniform 1 - shiny
                # roughness default instead.  (cpuwolf links Alpha
                # unconditionally; real Laminar _NML files are RGBA.)
                if (roughness_in is not None
                        and getattr(normal_img, "depth", 0) >= 32):
                    _gloss_to_roughness(ntex.outputs["Alpha"], (-420, -560))
                # No alpha -> Specular link in this mode: alpha is gloss,
                # not specular strength.  specular_in keeps the
                # spec_level default written above.
        elif spec.normal_texture:
            # Mode A — plain TEXTURE_NORMAL, 0.13.0 wiring verbatim.
            normal_img = load_image(spec.normal_texture, non_color=True)
            if normal_img is not None and normal_in is not None:
                ntex = _srgb_image_node(nodes, normal_img, "X-Plane Normal / Specular", (-760, -760))
                nmap = nodes.new("ShaderNodeNormalMap")
                nmap.location = (-420, -760)
                nmap.inputs["Strength"].default_value = 1.0
                links.new(ntex.outputs["Color"], nmap.inputs["Color"])
                links.new(nmap.outputs["Normal"], normal_in)
                if specular_in is not None:
                    # 0.13.0: the TEXTURE_NORMAL alpha channel is the specular
                    # map (OBJ8 spec: "The normal map contains specular
                    # strength in the alpha channel", modulated by
                    # GLOBAL_specular / ATTR_shiny_rat, which defaults to
                    # 0.0).  Wire alpha x master level into the BSDF
                    # Specular IOR Level.  Preview only: XPlane2Blender
                    # exports ATTR_shiny_rat from mat.specular_intensity,
                    # never from the node tree, so the export is unchanged.
                    # Images without an alpha channel report alpha 1.0, so
                    # the wiring is a no-op for them.  TEXTURE_MAP normal
                    # is excluded: its channels are Normal X / Normal Y
                    # per the spec, with no specular meaning for alpha.
                    mult = nodes.new("ShaderNodeMath")
                    mult.operation = "MULTIPLY"
                    mult.label = "NML alpha x specular"
                    mult.location = (-420, -560)
                    mult.inputs[1].default_value = spec_level
                    links.new(ntex.outputs["Alpha"], mult.inputs[0])
                    links.new(mult.outputs[0], specular_in)

    _configure_blending(mat, spec.blend_mode, spec.alpha_cutoff)
    return mat


# ---------------------------------------------------------------------------
# Mesh building
# ---------------------------------------------------------------------------

@dataclass
class ImportResult:
    object: bpy.types.Object
    mesh: bpy.types.Mesh
    parsed: ParsedObj
    materials: List[bpy.types.Material] = field(default_factory=list)
    missing_textures: List[str] = field(default_factory=list)
    failed_textures: List[str] = field(default_factory=list)
    skipped_indexed_triangles: int = 0
    animation_objects: List[bpy.types.Object] = field(default_factory=list)
    animated_node_count: int = 0
    visibility_node_count: int = 0
    manipulator_count: int = 0
    manipulator_applied: Dict[str, int] = field(default_factory=dict)
    light_count: int = 0
    light_level_count: int = 0
    light_objects: List[bpy.types.Object] = field(default_factory=list)
    emitter_count: int = 0
    emitter_objects: List[bpy.types.Object] = field(default_factory=list)
    # 0.10.0: True when the emitters were built as native XPlane2Blender
    # Particle Emitter Empties (exports via XP2B), False when they are
    # reference markers only.
    emitter_xp2b: bool = False
    magnet_count: int = 0
    magnet_objects: List[bpy.types.Object] = field(default_factory=list)
    # 0.12.0 (B2/B3): landing-gear wheels and line meshes.
    landing_gear_count: int = 0
    wheel_objects: List[bpy.types.Object] = field(default_factory=list)
    line_count: int = 0
    line_objects: List[bpy.types.Object] = field(default_factory=list)
    animation_mesh_count: int = 0
    animation_action_count: int = 0
    animation_empty_count: int = 0
    export_compatibility_applied: bool = False
    export_compatibility_available: bool = False
    export_visibility_datarefs: int = 0
    # 0.11.0 (A12): True when import_file re-ran the parse with hidden
    # geometry because few visible + many hidden triangles were found;
    # hidden_retry_message is the report sentence for it.
    hidden_retried: bool = False
    hidden_retry_message: str = ""
    # 0.8.0: automatic identification (None in manual mode) and the
    # collections the import landed in (None when a target collection
    # was supplied by the caller, e.g. the .acf operator).
    auto_detection: Optional[object] = None
    parent_collection: Optional[bpy.types.Collection] = None
    obj_collection: Optional[bpy.types.Collection] = None


def _xform12(m: Matrix) -> Tuple[float, ...]:
    """Row-major 3x4 Blender-space transform tuple for fast vertex maths."""
    return (
        m[0][0], m[0][1], m[0][2], m[0][3],
        m[1][0], m[1][1], m[1][2], m[1][3],
        m[2][0], m[2][1], m[2][2], m[2][3],
    )


def _build_blender_mesh_data_numpy(parsed: ParsedObj,
                                   tri_indices: Optional[Sequence[int]],
                                   tri_transforms):
    """Vectorised :func:`_build_blender_mesh_data` (numpy present, large
    mesh).  Must produce identical outputs to the pure-Python loop: same
    first-seen vertex order, same welded vertex values, same per-loop
    UVs/normals/materials, same degenerate-after-weld skip count.
    Transform arithmetic is elementwise in exactly the pure path's order
    (``m00*x + m01*y + m02*z + tx``, left to right) so transformed
    positions are bit-identical — a BLAS matmul could flip the sign of
    an exact zero.  The weld uses a void view of the -0.0-normalised
    positions (dict/== semantics merge -0.0 and +0.0, raw bytes do not);
    the stored vertices keep the original first-seen values, exactly
    like the dict weld.  Parsed normals are always unit length
    and the transforms are rigid rotations, so the renormalisation
    divisor can never be zero here (the pure path would raise
    ZeroDivisionError on one).
    """
    np = _np
    face_mats = parsed.face_materials
    ntri_total = len(face_mats)
    if tri_indices is None:
        tri_arr = np.arange(ntri_total, dtype=np.int64)
    else:
        tri_arr = np.asarray(tri_indices, dtype=np.int64)
    ntri = int(tri_arr.shape[0])
    if ntri == 0:
        return (array("f"), array("i"), array("f"), array("f"),
                array("I"), 0)

    pos = np.frombuffer(parsed.positions, dtype=np.float32).reshape(-1, 3)
    nrm = np.frombuffer(parsed.normals, dtype=np.float32).reshape(-1, 3)
    uv = np.frombuffer(parsed.uvs, dtype=np.float32).reshape(-1, 2)
    # Corners (ntri, 3, 3) as float64: float32 -> float64 is exact, so
    # weld equality matches the pure path's tuple keys exactly.
    corners = pos[tri_arr[:, None] * 3 + np.arange(3)].astype(np.float64)
    cnorm = nrm[tri_arr[:, None] * 3 + np.arange(3)].astype(np.float64)
    cuv = uv[tri_arr[:, None] * 3 + np.arange(3)].astype(np.float64)
    if tri_transforms is not None:
        xf = np.asarray(tri_transforms, dtype=np.float64).reshape(ntri, 3, 4)
        r = xf[:, :, 0:3]
        t = xf[:, :, 3]
        x = corners[:, :, 0]
        y = corners[:, :, 1]
        z = corners[:, :, 2]
        out = np.empty_like(corners)
        out[:, :, 0] = (x * r[:, 0, 0][:, None] + y * r[:, 0, 1][:, None]
                        + z * r[:, 0, 2][:, None] + t[:, 0][:, None])
        out[:, :, 1] = (x * r[:, 1, 0][:, None] + y * r[:, 1, 1][:, None]
                        + z * r[:, 1, 2][:, None] + t[:, 1][:, None])
        out[:, :, 2] = (x * r[:, 2, 0][:, None] + y * r[:, 2, 1][:, None]
                        + z * r[:, 2, 2][:, None] + t[:, 2][:, None])
        corners = out
        nx = cnorm[:, :, 0]
        ny = cnorm[:, :, 1]
        nz = cnorm[:, :, 2]
        rn = np.empty_like(cnorm)
        rn[:, :, 0] = (nx * r[:, 0, 0][:, None] + ny * r[:, 0, 1][:, None]
                       + nz * r[:, 0, 2][:, None])
        rn[:, :, 1] = (nx * r[:, 1, 0][:, None] + ny * r[:, 1, 1][:, None]
                       + nz * r[:, 1, 2][:, None])
        rn[:, :, 2] = (nx * r[:, 2, 0][:, None] + ny * r[:, 2, 1][:, None]
                       + nz * r[:, 2, 2][:, None])
        ln = np.sqrt((rn * rn).sum(axis=2))
        cnorm = rn / ln[:, :, None]

    flat = corners.reshape(ntri * 3, 3)
    # Fast row-unique via a void view (3x faster than np.unique(axis=0)
    # on 1.3M rows).  Dedup on a -0.0-normalised copy: dict/== semantics
    # merge -0.0 and +0.0, raw bytes do not.  The stored vertices keep
    # the ORIGINAL first-seen values, so -0.0 bits match the pure path.
    flat_norm = np.ascontiguousarray(flat + 0.0)
    void = flat_norm.view(
        np.dtype((np.void, flat_norm.dtype.itemsize * 3)))
    uniq, first_idx, inv = np.unique(
        void, return_index=True, return_inverse=True)
    # Restore first-seen order: order[k] is the unique row that appeared
    # k-th; new_id maps the sorted unique index to the first-seen id.
    order = np.argsort(first_idx, kind="stable")
    new_id = np.empty(len(uniq), dtype=np.int64)
    new_id[order] = np.arange(len(uniq), dtype=np.int64)
    loop_vertices = new_id[inv].reshape(ntri, 3)
    # Degenerate only after welding: two corners welded to one vertex.
    keep = ~((loop_vertices[:, 0] == loop_vertices[:, 1])
             | (loop_vertices[:, 1] == loop_vertices[:, 2])
             | (loop_vertices[:, 0] == loop_vertices[:, 2]))
    skipped = int(ntri - int(keep.sum()))
    kept_tris = tri_arr[keep]
    vertices = array("f")
    vertices.frombytes(np.ascontiguousarray(
        flat[first_idx[order]], dtype=np.float32).tobytes())
    loop_out = array("i")
    loop_out.frombytes(np.ascontiguousarray(
        loop_vertices[keep].reshape(-1), dtype=np.int32).tobytes())
    out_uvs = array("f")
    out_uvs.frombytes(np.ascontiguousarray(
        cuv[keep].reshape(-1, 2), dtype=np.float32).tobytes())
    out_normals = array("f")
    out_normals.frombytes(np.ascontiguousarray(
        cnorm[keep].reshape(-1, 3), dtype=np.float32).tobytes())
    out_mats = array("I")
    out_mats.frombytes(np.ascontiguousarray(
        np.frombuffer(face_mats, dtype=np.uint32)[kept_tris],
        dtype=np.uint32).tobytes())
    return vertices, loop_out, out_uvs, out_normals, out_mats, skipped


def _build_blender_mesh_data(parsed: ParsedObj, tri_indices: Optional[Sequence[int]] = None,
                             tri_transforms=None):
    """Create index buffers for Blender, welding corners by exact position.

    The OBJ vertex table may repeat a position at UV/normal seams.  Welding
    those corners gives a clean editable mesh; UVs and normals stay per-loop
    and are therefore preserved exactly.  ``tri_indices`` restricts the build
    to a subset of emitted triangles (used by the animation rig to split
    geometry per keyed node).  ``tri_transforms``, when given, is an optional
    sequence aligned with ``tri_indices`` holding one row-major 3x4 rigid
    transform (Blender space) per triangle; positions are transformed and
    normals rotated before welding so the bucket geometry lives directly in
    its rig node's local frame.
    """
    positions = parsed.positions
    normals = parsed.normals
    uvs = parsed.uvs
    face_mats = parsed.face_materials
    ntri = len(face_mats)

    # 0.8.1: numpy weld for large meshes; any failure falls back to the
    # pure-Python loop below (the reference implementation).
    if _np is not None and ntri >= _NUMPY_MIN_TRIS:
        try:
            return _build_blender_mesh_data_numpy(
                parsed, tri_indices, tri_transforms)
        except Exception:
            pass

    vertex_lookup: Dict[Tuple[float, float, float], int] = {}
    vertices = array("f")
    loop_vertices = array("i")
    out_uvs = array("f")
    out_normals = array("f")
    out_mats = array("I")
    skipped = 0

    tri_iter = range(ntri) if tri_indices is None else tri_indices
    for list_pos, tri in enumerate(tri_iter):
        corner = tri * 3
        xf = tri_transforms[list_pos] if tri_transforms is not None else None
        if xf is None:
            m00 = m11 = m22 = 1.0
            m01 = m02 = m10 = m12 = m20 = m21 = 0.0
            tx = ty = tz = 0.0
        else:
            m00, m01, m02, tx, m10, m11, m12, ty, m20, m21, m22, tz = xf
        vids = []
        for c in (corner, corner + 1, corner + 2):
            o = c * 3
            x = positions[o]
            y = positions[o + 1]
            z = positions[o + 2]
            if xf is not None:
                x, y, z = (
                    m00 * x + m01 * y + m02 * z + tx,
                    m10 * x + m11 * y + m12 * z + ty,
                    m20 * x + m21 * y + m22 * z + tz,
                )
            key = (x, y, z)
            vid = vertex_lookup.get(key)
            if vid is None:
                vid = len(vertex_lookup)
                vertex_lookup[key] = vid
                vertices.extend(key)
            vids.append(vid)
        if vids[0] == vids[1] or vids[1] == vids[2] or vids[0] == vids[2]:
            # Becomes degenerate only after sub-micron welding; drop it.
            skipped += 1
            continue
        loop_vertices.extend(vids)
        uo = tri * 6
        out_uvs.extend(uvs[uo:uo + 6])
        no = tri * 9
        if xf is None:
            out_normals.extend(normals[no:no + 9])
        else:
            for nc in (no, no + 3, no + 6):
                nx, ny, nz = normals[nc], normals[nc + 1], normals[nc + 2]
                rx = m00 * nx + m01 * ny + m02 * nz
                ry = m10 * nx + m11 * ny + m12 * nz
                rz = m20 * nx + m21 * ny + m22 * nz
                inv = 1.0 / math.sqrt(rx * rx + ry * ry + rz * rz)
                out_normals.extend((rx * inv, ry * inv, rz * inv))
        out_mats.append(face_mats[tri])

    return vertices, loop_vertices, out_uvs, out_normals, out_mats, skipped


# ---------------------------------------------------------------------------
# Collections hierarchy and .acf placement (0.8.0)
# ---------------------------------------------------------------------------
# Every import lands in ``<stem> / <file>.obj`` collections (DESIGN-0.8.md
# §2): a parent named after the file stem, one child named after the OBJ
# file with extension.  An .acf import uses the same shape with the .acf
# stem as the parent, so the outliner looks the same either way.  The rig
# structure inside the OBJ collection is unchanged from 0.7.0; each OBJ
# collection is that OBJ's export layer (the header Empty still carries
# the XPlane2Blender root/layer properties, exactly as in 0.7.0).

# Blender collection colour tags (display-only, cannot reach an export).
COLLECTION_TAG_COCKPIT = "COLOR_04"   # green
COLLECTION_TAG_PREFILL = "COLOR_03"   # yellow
COLLECTION_TAG_VR = "COLOR_05"        # blue (0.13.0 vrconfig)


def _new_collection(name: str, parent: bpy.types.Collection) -> bpy.types.Collection:
    """Create a collection (Blender uniquifies the name on collision) and
    link it under ``parent``."""
    collection = bpy.data.collections.new(name)
    parent.children.link(collection)
    return collection


def _get_or_create_child(parent: bpy.types.Collection,
                         name: str) -> bpy.types.Collection:
    """The (single) child collection with ``name``, created on first use."""
    for child in parent.children:
        if child.name == name:
            return child
    return _new_collection(name, parent)


def _set_collection_tag(collection: bpy.types.Collection, tag: str) -> None:
    try:
        collection.color_tag = tag
    except Exception:
        # Older/renamed enum values: the tag is display-only, never fatal.
        pass


def _apply_acf_placement(header_obj, slot) -> bool:
    """Apply one .acf slot's offset to the per-OBJ header Empty, once.

    ``slot`` carries ``offset`` (feet, A-space) and ``rotation`` (degrees).
    The offset lives on the header Empty only — never baked into mesh
    data — and is tagged (``xplane_acf_prt_ref`` = [x, y, z, the, psi,
    phi] as written, ``xplane_acf_source`` = .acf basename) so
    :func:`_clear_acf_placement` can remove it exactly.  Returns False
    when the placement is already applied (never stack it) or the offset
    is zero (nothing to do).
    """
    if header_obj.get("xplane_acf_prt_ref") is not None:
        return False
    if slot.offset == (0.0, 0.0, 0.0) and slot.rotation == (0.0, 0.0, 0.0):
        return False
    matrix = acf_offset_matrix(slot.offset[0], slot.offset[1], slot.offset[2],
                               slot.rotation[0], slot.rotation[1], slot.rotation[2])
    header_obj.matrix_basis = _matrix_from_rows(matrix) @ header_obj.matrix_basis
    header_obj["xplane_acf_prt_ref"] = [
        float(v) for v in (*slot.offset, *slot.rotation)]
    return True


def _set_wireframe_display(root_obj) -> int:
    """Show ``root_obj`` and its mesh descendants as wireframe (0.14.1).

    Prefill masks must stay in the view layer — excluding the
    collection drops them from the export (FIX-B) — but a solid
    untextured mask sits in front of the cockpit in the viewport.
    Wireframe display is viewport-only (it never reaches the
    export), so the cockpit stays visible while the prefill still
    roundtrips.  Returns the number of mesh objects changed.
    """
    changed = 0
    stack = [root_obj]
    seen = set()
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        try:
            if obj.type == "MESH":
                obj.display_type = "WIRE"
                changed += 1
            stack.extend(list(obj.children))
        except Exception:
            continue
    return changed


def _clear_acf_placement(header_obj) -> bool:
    """Remove a placement applied by :func:`_apply_acf_placement`.

    Multiplies by the exact inverse matrix, so a place/clear cycle
    returns every value bit-for-bit.  Returns False when no placement
    is recorded on the object.
    """
    prt = header_obj.get("xplane_acf_prt_ref")
    if prt is None:
        return False
    matrix = acf_offset_matrix(float(prt[0]), float(prt[1]), float(prt[2]),
                               float(prt[3]), float(prt[4]), float(prt[5]))
    header_obj.matrix_basis = (
        _matrix_from_rows(mat_inverse_rigid(matrix)) @ header_obj.matrix_basis)
    del header_obj["xplane_acf_prt_ref"]
    if "xplane_acf_source" in header_obj:
        del header_obj["xplane_acf_source"]
    return True


# ---------------------------------------------------------------------------
# Beta animation rig and XPlane2Blender export compatibility
# ---------------------------------------------------------------------------

ANIMATION_PREVIEW_FIRST_FRAME = 1.0
ANIMATION_PREVIEW_LAST_FRAME = 100.0


def _matrix_from_rows(values: Sequence[float]) -> Matrix:
    return Matrix((
        (values[0], values[1], values[2], values[3]),
        (values[4], values[5], values[6], values[7]),
        (values[8], values[9], values[10], values[11]),
        (values[12], values[13], values[14], values[15]),
    ))


def _node_leaf(node) -> str:
    if node.dataref:
        leaf = node.dataref.rsplit("/", 1)[-1]
    else:
        leaf = node.kind
    leaf = re.sub(r"[^A-Za-z0-9_.-]+", "_", leaf).strip("_")
    return leaf[:32] or node.kind


def _animated_node_labels(nodes) -> Dict[int, str]:
    """Readable, stable labels for the animated (keyed) and visibility Empties.

    Only keyed nodes and visibility nodes become Empties in the compact rig,
    so labels look like ``rot_flap1_deg`` / ``trans_gear_down`` /
    ``vis_annunciator_test_pressed`` instead of raw node indexes.
    Repeated dataref leaves get a numeric suffix.
    """
    labels: Dict[int, str] = {}
    bases: Dict[int, str] = {}
    counts: Dict[str, int] = {}
    for index, node in enumerate(nodes):
        if node.kind not in ("keyed_rot", "keyed_trans", "visibility"):
            continue
        if node.kind == "visibility":
            first = node.visibility[0].dataref if node.visibility else ""
            leaf = re.sub(r"[^A-Za-z0-9_.-]+", "_", first.rsplit("/", 1)[-1]).strip("_") if first else ""
            base = f"vis_{leaf}" if leaf else "vis"
        else:
            tag = "rot" if node.kind == "keyed_rot" else "trans"
            base = f"{tag}_{_node_leaf(node)}"
        bases[index] = base
        counts[base] = counts.get(base, 0) + 1
    for index, base in bases.items():
        labels[index] = base if counts[base] == 1 else f"{base}_{index:02d}"
    return labels


def _create_action(obj, action_name: str, channels) -> bpy.types.Action:
    """Create an Action with LINEAR F-curves.

    ``channels`` is a list of ``(data_path, index, [(frame, value), ...])``.
    Writing the F-curves directly avoids relying on operator context.
    The version handling (slotted Actions on 4.4+) lives in
    ``compat.new_action``; this stays as the single call site.
    """
    return compat.new_action(obj, action_name, channels)


def _preview_frame_table(nodes):
    """Whole-frame preview timeline, shared by everything driven by a dataref.

    Frame 0 is reserved for the native rest pose (dataref 0, as written
    in the OBJ).  Every distinct dataref value
    used by the keyed nodes of one dataref gets an integer frame starting at 1
    (normally spread over 1..100 and extended only if whole frames would
    collide).  Whole frames are what the XPlane2Blender exporter samples
    (``int(keyframe.co[0])``), so the exported OBJ keys are exact.

    Returns ``(domains, frames, preview_last)``:
    ``domains`` maps dataref -> (lo, hi); ``frames`` maps dataref ->
    {dataref_value: frame}; ``preview_last`` is the highest frame used.
    """
    domains: Dict[str, Tuple[float, float]] = {}
    values_by_dataref: Dict[str, set] = {}
    for node in nodes:
        if node.kind not in ("keyed_rot", "keyed_trans") or not node.keys:
            continue
        values = [key[0] for key in node.keys]
        lo, hi = min(values), max(values)
        if hi <= lo:
            continue
        previous = domains.get(node.dataref)
        if previous is not None:
            lo = min(lo, previous[0])
            hi = max(hi, previous[1])
        domains[node.dataref] = (lo, hi)
        values_by_dataref.setdefault(node.dataref, set()).update(values)

    span = ANIMATION_PREVIEW_LAST_FRAME - ANIMATION_PREVIEW_FIRST_FRAME
    frames_by_dataref: Dict[str, Dict[float, float]] = {}
    preview_last = ANIMATION_PREVIEW_LAST_FRAME
    for dataref, (lo, hi) in domains.items():
        frames: Dict[float, float] = {}
        previous_frame = int(ANIMATION_PREVIEW_FIRST_FRAME) - 1
        for value in sorted(values_by_dataref.get(dataref, ())):
            t = (value - lo) / (hi - lo) if hi > lo else 0.0
            frame = int(round(ANIMATION_PREVIEW_FIRST_FRAME + span * t))
            frame = max(frame, previous_frame + 1)
            frames[value] = float(frame)
            previous_frame = frame
        if frames:
            preview_last = max(preview_last, max(frames.values()))
        frames_by_dataref[dataref] = frames
    return domains, frames_by_dataref, float(preview_last)


def _rotation_axis_blender(axis) -> Tuple[float, float, float]:
    bx, by, bz = xp_to_blender_vec(axis[0], axis[1], axis[2])
    length = math.sqrt(bx * bx + by * by + bz * bz)
    if length <= 1e-12:
        return (0.0, 0.0, 1.0)
    return (bx / length, by / length, bz / length)


def _own_key_frames(keys, base_frames):
    """Per-key preview frames for one node's sorted key list (0.10.0).

    Duplicate dataref values (detent steps: two keys with the same value
    and different outputs) get distinct adjacent frames, so the shared
    dataref curve carries one key per frame and XPlane2Blender writes
    both step keys back (it builds one XPlaneKeyframe per keyframe point
    of the dataref-value F-curve and writes one ANIM_*_key per keyframe
    — see DESIGN-0.10 §0.2).  The first key at a value takes the shared
    base frame, the second takes base+1, and so on; the monotonic guard
    also covers a duplicate offset landing on the next distinct value's
    base frame.  Returns ``[(frame, value, outputs), ...]`` in key order
    (stable sort, so file order among equal values is preserved).
    """
    frames = []
    seen = {}
    previous = 0
    for value, outputs in sorted(keys, key=lambda item: item[0]):
        occurrence = seen.get(value, 0)
        seen[value] = occurrence + 1
        frame = int(base_frames[value]) + occurrence
        frame = max(frame, previous + 1)
        frames.append((float(frame), value, outputs))
        previous = frame
    return frames


def _preview_points(own_key_frames, domain, base_frames, rest_output, transform):
    """Sorted ``(frame, output)`` list: frame 0 rest + keyed preview frames.

    ``own_key_frames`` is the per-key list from :func:`_own_key_frames`
    (one entry per key, duplicates included).  The shared-domain edges
    are added when this node has no key there, evaluated with the same
    linear extrapolation X-Plane uses, so every node driven by the
    dataref sweeps the full shared range while scrubbing.  An edge point
    whose base frame is already one of this node's own frames (a
    duplicate offset can land on it) is shifted to the next free frame.
    Returns ``(points, edge_frames)``: the edge frames are recorded on
    the Empty so the rig validator can tell them apart from a real
    frame mismatch (DESIGN-0.10 §0.5).
    """
    own_keys = [(value, values) for _, value, values in own_key_frames]
    points = [(0.0, rest_output)]
    own_values = set()
    own_frames = set()
    for frame, value, values in own_key_frames:
        own_values.add(value)
        own_frames.add(frame)
        points.append((frame, transform(values)))
    edge_frames = []
    if domain is not None:
        for edge in domain:
            if edge in own_values:
                continue
            frame = base_frames[edge]
            while frame in own_frames:
                frame += 1
            own_frames.add(frame)
            edge_frames.append(frame)
            points.append((frame, transform(_keys_value_at(own_keys, edge))))
    points.sort(key=lambda item: item[0])
    return points, edge_frames


# ---------------------------------------------------------------------------
# XPlane2Blender 4.5.x export compatibility (beta)
# ---------------------------------------------------------------------------

def _xp2b_available() -> bool:
    """True when the XPlane2Blender add-on is registered in this Blender."""
    return (
        hasattr(bpy.types.Object, "xplane")
        and hasattr(bpy.types.Material, "xplane")
    )


def _xp2b_version_str():
    """Detected XPlane2Blender version as "4.4.0", or None.

    0.14.0: the version is reported only, never a gate (the patch
    guard is structural, DESIGN-0.12.2).
    """
    try:
        import io_xplane2blender as xp
        version = xp.bl_info.get("version", (0, 0, 0))
        return ".".join(str(v) for v in version)
    except Exception:
        return None


def _export_compat_notice():
    """(level, text) notice about XP2B export compatibility, for the report.

    0.14.0: export compatibility is always attempted when
    XPlane2Blender is detected — there is no longer a user-facing
    option.  The notice says what happened on THIS import.  The
    patch attempt is cheap: ensure_patched() returns immediately
    when the patch is already active in this Blender session.

    The absent case deliberately does NOT quote patch_state(): the
    patch module can report "applied" while XPlane2Blender is merely
    installed but not enabled (it patches the importable-but-
    unregistered classes — probed 2026-12-26), so the state would
    misstate the reason.  The reason there is the measured fact
    itself: XPlane2Blender is not registered.  patch_state() is
    quoted only in the patch-refused case, where it genuinely
    carries the reason.
    """
    state = _ensure_xp2b_patch()
    if _xp2b_available():
        version = _xp2b_version_str()
        who = f"XPlane2Blender {version}" if version else "XPlane2Blender"
        if state.startswith("applied"):
            return ("INFO",
                    f"{who} detected; export compatibility active")
        return ("WARNING",
                f"{who} detected, but the export compatibility patch "
                f"could not apply ({state}); import proceeded with "
                "export compatibility configured, but without the "
                "XP2B patch — LINES / LOAD_CENTER / RAIN_friction / "
                "THERMAL_source will not export")
    return ("WARNING",
            "XPlane2Blender is not installed/enabled; import "
            "proceeded without export compatibility")


def _xp2b_ready(obj) -> bool:
    xplane = getattr(obj, "xplane", None)
    if xplane is None:
        return False
    return (
        hasattr(xplane, "isExportableRoot")
        and hasattr(xplane, "layer")
        and hasattr(xplane, "datarefs")
    )


# 0.12.0 (B1): the XPlane2Blender device-name enum (xplane_props.py /
# xplane_constants.py DEVICE_*).  A cockpit-device name that is not in
# this set is written as a "Plugin Device" with the raw name in
# ``plugin_device`` — XP2B writes exactly that back.
_XP2B_DEVICE_NAMES = frozenset({
    "GNS430_1", "GNS430_2", "GNS530_1", "GNS530_2",
    "CDU739_1", "CDU739_2", "G1000_PFD1", "G1000_MFD", "G1000_PFD2",
    "CDU815_1", "CDU815_2", "Primus_PFD_1", "Primus_PFD_2",
    "Primus_MFD_1", "Primus_MFD_2", "Primus_MFD_3",
    "Primus_RMU_1", "Primus_RMU_2", "MCDU_1", "MCDU_2",
    "Plugin Device",
})


def _set_lod_vector(obj, lod_indices) -> bool:
    """Set ``override_lods`` + the ``lod`` vector on one object (B1).

    ``lod_indices`` is the set of LOD buckets (0-3) this object belongs
    to.  Returns False when the object has no XP2B LOD props or no
    valid bucket was given — the object keeps its default vector.

    THE TRAP (xplane_bone.py:77-97, xplane_commands.py:156-166): an
    all-False ``lod`` vector means the object is written in NO bucket,
    so a vector must never be left all-False.  ``valid`` is non-empty
    by construction here (a record with lod >= 4 was dropped at parse
    time and never reaches this call).
    """
    try:
        xp = obj.xplane
        if not hasattr(xp, "override_lods") or not hasattr(xp, "lod"):
            return False
        valid = {int(i) for i in lod_indices if 0 <= int(i) < 4}
        if not valid:
            return False
        xp.override_lods = True
        for i in range(4):
            xp.lod[i] = i in valid
        return True
    except Exception:
        return False


def _ensure_xp2b_patch() -> str:
    """Apply the bundled XP2B patch (``xplane_patch_xp2b``) if present.

    Returns the patch state string (see :func:`patch_state` in the
    patch module).  Never raises — a missing patch module or a failed
    patch simply means LINES / LOAD_CENTER / RAIN_friction /
    THERMAL_source do not export (the patch-off degradation).
    """
    try:
        from . import xplane_patch_xp2b
        xplane_patch_xp2b.ensure_patched()
        return xplane_patch_xp2b.patch_state()
    except Exception as exc:  # noqa: BLE001 - patch is optional
        return f"unavailable: bundled patch module could not load ({exc})"


def _device_suffix(name: str) -> str:
    """Sanitise a cockpit-device name for a mesh-name suffix."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_") or "device"


def _specs_by_usage(parsed: ParsedObj) -> List[MaterialSpec]:
    counts: Dict[int, int] = {}
    for mat_index in parsed.face_materials:
        counts[int(mat_index)] = counts.get(int(mat_index), 0) + 1
    return sorted(
        parsed.material_specs,
        key=lambda spec: (-counts.get(int(spec.index), 0), int(spec.index)),
    )


def _layer_texture(specs: Sequence[MaterialSpec], attribute: str) -> str:
    for spec in specs:
        value = getattr(spec, attribute, None)
        if value:
            return normalize_texture_path(value) or str(value).replace("\\", "/")
    return ""


def _layer_texture_set(specs: Sequence[MaterialSpec]):
    """One texture set for the export layer, preferring a single material.

    XPlane2Blender has one texture set per OBJ, so mixing the base texture
    of the most used material with the normal map of another material can
    apply the wrong normal map.  Take every map from the dominant material
    when it has one, and only fill a missing slot from another material.
    Returns ``(textures, mixed)`` where ``textures`` maps the six texture
    attributes and ``mixed`` is True when slots came from different specs.

    0.12.0 (C4): the TEXTURE_MAP slots join the set — the 0.11.0
    ``gloss_texture`` merged material_gloss + gloss into one slot, and
    the importer set only one layer prop, so a file with a real
    TEXTURE_MAP normal/material_gloss/gloss triple lost two of them.
    """
    attributes = ("base_texture", "lit_texture", "normal_texture",
                  "gloss_texture", "map_normal_texture",
                  "material_gloss_texture")
    textures: Dict[str, str] = {}
    mixed = False
    if not specs:
        return {attr: "" for attr in attributes}, False
    dominant = specs[0]
    for attr in attributes:
        value = getattr(dominant, attr, None)
        if value:
            textures[attr] = normalize_texture_path(value) or str(value).replace("\\", "/")
            continue
        fallback = _layer_texture(specs[1:], attr)
        textures[attr] = fallback
        if fallback:
            mixed = True
    return textures, mixed


# 0.14.0 (DESIGN-invisible.md): viewport look for no-draw /
# camera-collision materials — green 50% alpha for no-draw, red 10%
# for camera collision (camera wins when a batch carries both),
# roughness 0.3.  Same values as cpuwolf's STATE_LOOK.
_INVISIBLE_LOOK = {"no_draw": ((0.0, 1.0, 0.0), 0.5),
                   "camera": ((1.0, 0.0, 0.0), 0.1)}
_INVISIBLE_ROUGHNESS = 0.3


def _paint_invisible_material(mat, spec: MaterialSpec) -> bool:
    """Paint a no-draw / camera-collision material for the viewport (0.14.0).

    DESIGN-invisible.md (verdict SAFE): the paint mutates ONLY
    viewport-only fields of the material the importer already
    creates — the Principled BSDF's Base Color / Alpha / Roughness
    sockets (cutting any texture link into them first, so a texture
    cannot win over the paint; the image node stays, unlinked),
    ``blend_method`` BLEND and ``diffuse_color`` (the Solid-mode
    colour).  It never touches any ``mat.xplane.*`` property, never
    adds a texture, never hides the mesh, and never paints a drawn
    material.  The gate is the finished draw/solid_camera pair on
    the spec — the same pair ``_configure_material_for_xp2b`` just
    wrote to ``mat.xplane`` — with camera collision winning over
    no-draw.  Returns True when the material was painted.
    """
    if getattr(spec, "solid_camera", False):
        colour, alpha = _INVISIBLE_LOOK["camera"]
    elif getattr(spec, "draw_disabled", False):
        colour, alpha = _INVISIBLE_LOOK["no_draw"]
    else:
        return False
    try:
        bsdf = next((n for n in mat.node_tree.nodes
                     if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    except Exception:
        return False
    if bsdf is None:
        return False
    try:
        # Cut the links into Base Color / Alpha first: a linked
        # texture wins over the socket value, so setting the sockets
        # alone would leave the object looking exactly as it did.
        # Blender hands out fresh Python wrappers per access, so the
        # node is compared with == (and the socket by name).
        for link in list(mat.node_tree.links):
            if (link.to_node == bsdf
                    and link.to_socket.name in ("Base Color", "Alpha")):
                mat.node_tree.links.remove(link)
        bsdf.inputs["Base Color"].default_value = (
            colour[0], colour[1], colour[2], 1.0)
        bsdf.inputs["Alpha"].default_value = alpha
        bsdf.inputs["Roughness"].default_value = _INVISIBLE_ROUGHNESS
        try:
            mat.blend_method = "BLEND"
        except Exception:
            pass
        try:
            mat.diffuse_color = (colour[0], colour[1], colour[2], alpha)
        except Exception:
            pass
    except Exception:
        return False
    return True


def _configure_material_for_xp2b(mat, spec: MaterialSpec) -> bool:
    """Mirror MaterialSpec on XPlane2Blender's ``mat.xplane`` properties."""
    xplane = getattr(mat, "xplane", None)
    if xplane is None or not hasattr(xplane, "draw") or not hasattr(xplane, "blend_v1000"):
        return False
    try:
        # 0.10.0: a no-draw (ATTR_draw_disable) batch gets draw=False, so
        # the re-export writes ATTR_draw_disable again — hidden
        # click-spots stay hidden in the sim (DESIGN-0.10 §1).
        xplane.draw = not spec.draw_disabled
        # 0.10.0: camera collision (ATTR_solid_camera, DESIGN-0.10 §2.2).
        # XPlane2Blender writes ATTR_solid_camera when True, else
        # ATTR_no_solid_camera (xplane_material.py:186-190); the
        # per-material flag is only as precise as the bucket split — a
        # bucket merges batches, so a mixed bucket exports the dominant
        # material's flag (see the roundtrip test).
        if hasattr(xplane, "solid_camera"):
            xplane.solid_camera = bool(spec.solid_camera)
        # 0.11.0 (DESIGN-0.11 A2/A3/A4/A5): the remaining per-material
        # state.  XP2B writes ATTR_hard[_deck]/ATTR_no_hard from
        # surfaceType + deck (xplane_material.py:176-184), ATTR_poly_os
        # only when > 0 (:119-120) — the missing reset is added by the
        # caller, see _apply_poly_os_resets — ATTR_shadow/ATTR_no_shadow
        # from shadow_local (:159-165, never for panel/device
        # materials), ATTR_draped/ATTR_no_draped from draped (:167-172).
        if hasattr(xplane, "surfaceType"):
            xplane.surfaceType = spec.hard_surface or "none"
        if hasattr(xplane, "deck"):
            xplane.deck = bool(spec.hard_deck)
        if hasattr(xplane, "poly_os"):
            xplane.poly_os = max(0, int(spec.poly_os))
        if hasattr(xplane, "shadow_local"):
            xplane.shadow_local = bool(spec.shadow_local)
        if hasattr(xplane, "draped"):
            xplane.draped = bool(spec.draped)
        # X-Plane 10+ blend modes understood by XPlane2Blender:
        # "off" -> ATTR_no_blend <ratio>, "on" -> ATTR_blend, "shadow" -> ATTR_shadow_blend.
        xplane.blend_v1000 = {
            "no_blend": "off",
            "shadow": "shadow",
        }.get(spec.blend_mode, "on")
        xplane.blendRatio = max(0.0, min(1.0, float(spec.alpha_cutoff)))
    except Exception:
        return False
    try:
        # 0.14.2: the effective specular level per the OBJ spec —
        # ATTR_shiny_rat when explicitly set for the batch (even 0:
        # a matte batch under a nonzero GLOBAL_specular), else the
        # file-global GLOBAL_specular.  Before, an explicit
        # ATTR_shiny_rat 0 folded to the global value and the batch
        # came back shiny (measured S7: GLOBAL_specular 1 +
        # ATTR_shiny_rat 0 exported as ATTR_shiny_rat 1).
        if getattr(spec, "shiny_set", False):
            shiny = float(spec.shiny)
        else:
            shiny = float(spec.specular)
        mat.specular_intensity = max(0.0, min(1.0, shiny))
        # 0.14.2 (hook P14): mark the material so the export hook
        # restores this level for the material classes XPlane2Blender
        # never writes ATTR_shiny_rat for (cockpit, metalness).
        # Set atomically with the value: a material without the
        # marker keeps stock XP2B behaviour exactly.
        mat["xplane_obj_importer_specular"] = True
    except Exception:
        pass
    # 0.12.0 (C5): ATTR_cockpit_device — 0.11.0 only counted the params,
    # never stored them, so every device material exported as a plain
    # panel.  The device tuple joins the bucket key (see
    # _build_animated_objects), so one mesh never mixes devices.
    try:
        device = getattr(spec, "cockpit_device", None)
        if device is not None:
            name, bus, channel, auto_adjust, luminance = device
            xplane.cockpit_feature = "device"
            if name in _XP2B_DEVICE_NAMES:
                xplane.device_name = name
            else:
                # Unknown device: XP2B writes plugin_device + the raw
                # name (xplane_material.py:240-254).
                xplane.device_name = "Plugin Device"
                xplane.plugin_device = str(name)
            bus = int(bus)
            for i in range(6):
                if hasattr(xplane, f"device_bus_{i}"):
                    setattr(xplane, f"device_bus_{i}",
                            bool(bus & (1 << i)))
            if hasattr(xplane, "device_lighting_channel"):
                # 0.14.0 (C3): XPlane2Blender's device_lighting_channel
                # IntProperty has min=0, so a file value of -1 ("no
                # rheostat", e.g. sf50/G1000_screens.obj PFD1/MFD)
                # clamps to 0 on assignment and the re-export loses
                # it.  The true channel is kept on the material as a
                # custom property; the P10 patch hook restores it into
                # the ATTR_cockpit_device line at export time.
                xplane.device_lighting_channel = int(channel)
                if int(channel) < 0:
                    try:
                        mat["xplane_device_lighting_channel"] = int(channel)
                    except Exception:
                        pass
            if hasattr(xplane, "device_auto_adjust"):
                xplane.device_auto_adjust = bool(auto_adjust)
            if luminance is not None:
                if hasattr(xplane, "cockpit_feature_use_luminance"):
                    xplane.cockpit_feature_use_luminance = True
                if hasattr(xplane, "cockpit_feature_luminance"):
                    xplane.cockpit_feature_luminance = max(
                        1, min(60000, int(luminance)))
        else:
            xplane.cockpit_feature = "panel" if spec.cockpit_mode else "none"
        if hasattr(xplane, "cockpit_region"):
            # Bare ATTR_cockpit_region corresponds to region 0 ("0" = no
            # number).  0.11.0 (DESIGN-0.11 A8): XP2B's material prop is
            # 1-based — it writes int(prop) - 1 — so file region N maps
            # to str(N + 1); 0.10.0 wrote str(N) and exported region 1
            # as 0 (off by one).
            region = spec.cockpit_region
            xplane.cockpit_region = (
                str(int(region) + 1) if region is not None else "0")
    except Exception:
        pass
    # 0.14.1 (FIX-B): ATTR_cockpit_hud — stock XPlane2Blender
    # declares the attribute but never sets it, so a file carrying
    # it (the F-14's legacy HUD quad) loses it on re-export.  Keep
    # the flag on the material as a custom property; the P13 patch
    # hook restores it into the collected cockpit attributes at
    # export time.  Materials without it are untouched.
    try:
        if getattr(spec, "cockpit_hud", False):
            mat["xplane_cockpit_hud"] = True
    except Exception:
        pass
    # 0.12.0 (C3): trailing luminance on ATTR_cockpit / _region /
    # _lit_only (a device already set its own luminance above) — the
    # XP2B props only exist from version 1200 (xplane_props.py:
    # 2391-2400); the version raise in _configure_export_compatibility
    # covers it.
    try:
        luminance = getattr(spec, "cockpit_luminance", None)
        if (luminance is not None
                and getattr(spec, "cockpit_device", None) is None):
            if hasattr(xplane, "cockpit_feature_use_luminance"):
                xplane.cockpit_feature_use_luminance = True
            if hasattr(xplane, "cockpit_feature_luminance"):
                xplane.cockpit_feature_luminance = max(
                    1, min(60000, int(luminance)))
    except Exception:
        pass
    # Attributes XPlane2Blender has no dedicated property for are passed
    # through as custom attributes (written verbatim before TRIS).
    custom = []
    if spec.cull is False:
        custom.append(("ATTR_no_cull", ""))
    if any(abs(float(c) - 1.0) > 1e-4 for c in spec.diffuse):
        custom.append(("ATTR_diffuse_rgb", " ".join(f"{float(c):.6g}" for c in spec.diffuse)))
    if any(abs(float(c)) > 1e-5 for c in spec.emission):
        custom.append(("ATTR_emission_rgb", " ".join(f"{float(c):.6g}" for c in spec.emission)))
    try:
        collection = xplane.customAttributes
        existing = {item.name for item in collection}
        for name, value in custom:
            if name in existing:
                continue
            item = collection.add()
            item.name = name
            item.value = value
    except Exception:
        pass
    return True


def _apply_poly_os_resets(mesh_objects, materials, specs):
    """0.11.0 (DESIGN-0.11 A3): emit the ATTR_poly_os reset XP2B cannot.

    XPlane2Blender writes ``ATTR_poly_os <n>`` only when ``poly_os > 0``
    and never emits the ``ATTR_poly_os 0`` reset (its resetter is
    neutered by the WHITE_LIST), so a plain batch after a poly_os batch
    inherits the offset in the sim.  The importer-side fix: when any
    batch in the file has ``poly_os > 0``, add a custom material
    attribute ``ATTR_poly_os = "0"`` to every mesh whose slot-0
    material has ``poly_os == 0``.  The custom attribute is the only
    ATTR_poly_os on that material, so XP2B writes ``ATTR_poly_os 0``
    once per poly_os>0 -> 0 transition (deduped by value), and nothing
    when the file has no poly_os at all.  Harmless if XP2B ever learns
    the reset (deduped by value).  ``mesh_objects`` are the built mesh
    objects; ``materials``/``specs`` are parallel lists (materials[i]
    is built from specs[i]).
    """
    if not _xp2b_available():
        return
    if not any(getattr(spec, "poly_os", 0) > 0 for spec in specs):
        return
    spec_by_material = {}
    for index, mat in enumerate(materials):
        spec_by_material[id(mat)] = specs[index] if index < len(specs) else None
    for obj in mesh_objects:
        if obj.type != "MESH" or not obj.material_slots:
            continue
        mat = obj.material_slots[0].material
        if mat is None:
            continue
        spec = spec_by_material.get(id(mat))
        if spec is None or getattr(spec, "poly_os", 0) != 0:
            continue
        xplane = getattr(mat, "xplane", None)
        if xplane is None or not hasattr(xplane, "customAttributes"):
            continue
        try:
            existing = {item.name for item in xplane.customAttributes}
            if "ATTR_poly_os" in existing:
                continue
            item = xplane.customAttributes.add()
            item.name = "ATTR_poly_os"
            item.value = "0"
            item.weight = 1000
        except Exception:
            pass


def _mirror_layer_to_collections(root_obj, layer, *, warnings):
    """0.12.1 (Fix A): mirror the export layer onto the OBJ's collections.

    XPlane2Blender keeps one ``XPlaneLayer`` per object AND one per
    collection (separate storages).  The exporter reads the OBJECT's
    layer for an object root, but the Scene panel ("Root Collections")
    shows the COLLECTION's layer — so a user looking at the panel saw
    empty Default/Night/Normal fields even though the object layer was
    filled.  Copy the display-relevant fields (name, export type and
    the texture slots) onto every collection that owns the root object
    (never the scene master collection).  Never sets
    ``is_exportable_collection``: the collection must not become a
    second export root.  Returns the list of collections written to
    (empty when nothing could be mirrored).
    """
    try:
        import bpy
        scene_collection = bpy.context.scene.collection
    except Exception:
        scene_collection = None
    try:
        collections = [c for c in root_obj.users_collection
                       if c is not scene_collection]
    except Exception:
        collections = []
    if not collections:
        warnings.append(
            "export layer could not be mirrored to the OBJ collection "
            "(root object is in no collection); the XPlane2Blender Scene "
            "panel will show empty texture fields")
        return []
    # 0.12.1: a single-OBJ import wraps the OBJ in a pair of
    # collections, <stem> / <file>.obj, and the root object lives in
    # the inner one — but the user looks at the OUTER one in the
    # Scene panel, so mirror to a wrapper parent too.  Only when the
    # parent holds this one OBJ collection: an .acf aircraft
    # collection holds several OBJ collections, and mirroring one
    # OBJ's textures onto it would be wrong.
    try:
        all_collections = list(bpy.data.collections)
    except Exception:
        all_collections = []
    wrappers = []
    frontier = list(collections)
    while frontier:
        child = frontier.pop()
        for parent in all_collections:
            if parent is scene_collection:
                continue
            try:
                # NOTE: `child in parent.children` raises on
                # bpy_prop_collection — iterate explicitly instead.
                children = list(parent.children)
            except Exception:
                continue
            is_parent = any(c is child for c in children)
            only_child = len(children) == 1
            if is_parent and only_child and parent not in collections \
                    and parent not in wrappers:
                wrappers.append(parent)
                frontier.append(parent)
    collections = collections + wrappers
    fields = ("name", "export_type", "texture", "texture_lit",
              "texture_normal", "texture_map_normal",
              "texture_map_material_gloss", "texture_map_gloss")
    written = []
    for coll in collections:
        try:
            coll_layer = coll.xplane.layer
        except Exception as exc:  # noqa: BLE001 - XP2B layer missing
            warnings.append(
                f"export layer could not be mirrored to collection "
                f"'{coll.name}': {exc}")
            continue
        written.append(coll)
        for field in fields:
            try:
                if hasattr(layer, field) and hasattr(coll_layer, field):
                    setattr(coll_layer, field, getattr(layer, field))
            except Exception as exc:  # noqa: BLE001 - one bad field
                warnings.append(
                    f"export layer field '{field}' could not be mirrored "
                    f"to collection '{coll.name}': {exc}")
    return written


def _configure_export_compatibility(root_obj, base_name: str, parsed: ParsedObj,
                                    materials: Sequence[bpy.types.Material],
                                    cockpit: Optional[bool] = None) -> Tuple[bool, bool]:
    """Mark the imported root and materials as an XPlane2Blender exportable layer.

    Returns ``(available, applied)``.  ``available`` is False when the
    XPlane2Blender add-on is not registered (nothing is written then).

    ``cockpit`` overrides the layer decision: ``None`` (manual mode) uses
    ``parsed.is_cockpit`` exactly as in 0.7.0; a bool (automatic
    identification) uses the detected layer instead, and when the detected
    cockpit layer has no cockpit material to take a panel mode from, the
    layer gets ``cockpit_panel_mode = "cockpit"`` so the panel texture is
    treated as dynamic on re-export (DETECTION-DESIGN.md D2).

    Notes on the exporter's model: one layer/OBJ has a single texture set and
    each mesh object contributes its first material slot, so the layer gets the
    textures of the most used material and every mesh bucket puts its dominant
    material in slot 0.
    """
    if not _xp2b_available() or not _xp2b_ready(root_obj):
        return False, False
    specs = _specs_by_usage(parsed)
    # 0.12.0: non-fatal export-compatibility notes collected here and
    # stored on the root as xplane_export_compatibility_warnings.
    compat_warnings: List[str] = []
    # 0.8.0: the effective cockpit decision (detected, or parsed in
    # manual mode).  It gates manipulators/cockpit attributes on export.
    effective_cockpit = parsed.is_cockpit if cockpit is None else bool(cockpit)
    try:
        xplane = root_obj.xplane
        xplane.isExportableRoot = True
        layer = xplane.layer
        layer.name = base_name
        # 0.7.0: cockpit OBJs (manipulators or cockpit materials) must
        # export as "cockpit", or XPlane2Blender silently drops manipulators
        # and cockpit attributes.  0.6.0 hardcoded "aircraft" here.
        layer.export_type = "cockpit" if effective_cockpit else "aircraft"
        # 0.11.0 (DESIGN-0.11 A5/§0.3): a draped file imported as
        # aircraft/cockpit FAILS XP2B validation outright
        # (validateAircraft/validateCockpit forbid draped), so switch
        # the export type to scenery when any batch is draped and the
        # file has no cockpit signal.  A file that is both draped and
        # cockpit-bearing is contradictory (XP2B fails it under every
        # type); the cockpit signal wins and the parser warns.
        if (not effective_cockpit and hasattr(layer, "export_type")
                and any(getattr(spec, "draped", False)
                        for spec in parsed.material_specs)):
            layer.export_type = "scenery"
        # 0.10.0 (PARTICLE-DESIGN §5.3): the particle system file,
        # verbatim — set here, in the same import that builds the
        # native emitter Empties, so name + layer property are atomic.
        # Only a .pss value is set: anything else would make XP2B log
        # an export error the moment an emitter Empty exists.
        if (parsed.particle_system
                and parsed.particle_system.endswith(".pss")):
            layer.particle_system_file = parsed.particle_system
    except Exception:
        return True, False
    try:
        root_obj["xplane_export_type"] = str(layer.export_type)
        root_obj["xplane_is_cockpit"] = bool(effective_cockpit)
    except Exception:
        pass

    # ---- layer header attributes ----------------------------------------
    # Prefer one complete texture set (the dominant material's); see
    # _layer_texture_set.  ``texture_mixed`` records when slots had to be
    # filled from different materials, so the user can check the result.
    textures, texture_mixed = _layer_texture_set(specs)
    try:
        root_obj["xplane_export_texture_mixed"] = bool(texture_mixed)
    except Exception:
        pass
    try:
        layer.texture = textures["base_texture"]
        layer.texture_lit = textures["lit_texture"]
    except Exception as exc:  # noqa: BLE001 - 0.12.1: never silent here
        compat_warnings.append(
            f"layer texture/texture_lit could not be set: {exc}")
    # 0.12.0 (C4): the TEXTURE_MAP 3-slot fix.  TEXTURE_MAP + a
    # TEXTURE_NORMAL together ERROR the export (xplane_file.py:681-687),
    # so when any TEXTURE_MAP slot is present the TEXTURE_MAP form wins
    # and TEXTURE_NORMAL is dropped with a warning — never silently.
    # The same guard forbids TEXTURE_MAP material_gloss TOGETHER WITH
    # TEXTURE_MAP gloss (validateOptions, same lines) even though the
    # spec allows both usages — DESIGN-0.12 §5.4 expected all three
    # lines to export, but XPlane2Blender 4.5.0 refuses that file
    # outright.  So a two-gloss file keeps material_gloss (its R
    # channel carries the material, its G channel the gloss) and drops
    # gloss with a warning; the parse itself is lossless (all three
    # slots are stored), only the XP2B export is lossy here.
    normal = textures["normal_texture"]
    map_normal = textures["map_normal_texture"]
    material_gloss = textures["material_gloss_texture"]
    gloss = textures["gloss_texture"]
    try:
        if map_normal or material_gloss or gloss:
            if normal:
                compat_warnings.append(
                    "TEXTURE_MAP is present, so TEXTURE_NORMAL "
                    f"'{normal}' is dropped (XPlane2Blender errors the "
                    "export when both are present)")
            if material_gloss and gloss:
                compat_warnings.append(
                    "TEXTURE_MAP material_gloss and TEXTURE_MAP gloss "
                    f"are both present; XPlane2Blender refuses to export "
                    f"both, so gloss '{gloss}' is dropped (the "
                    "material_gloss texture carries the gloss channel too)")
                gloss = ""
            if map_normal and hasattr(layer, "texture_map_normal"):
                layer.texture_map_normal = map_normal
            if material_gloss and hasattr(layer, "texture_map_material_gloss"):
                layer.texture_map_material_gloss = material_gloss
            if gloss and hasattr(layer, "texture_map_gloss"):
                layer.texture_map_gloss = gloss
        elif normal:
            layer.texture_normal = normal
    except Exception as exc:  # noqa: BLE001 - 0.12.1: never silent here
        compat_warnings.append(
            f"layer texture_normal/TEXTURE_MAP slots could not be set: {exc}")
    try:
        if hasattr(layer, "blend_glass"):
            layer.blend_glass = any(spec.blend_mode == "glass" for spec in specs)
        if hasattr(layer, "normal_metalness"):
            layer.normal_metalness = any(spec.metalness for spec in specs)
    except Exception:
        pass
    # 0.11.0 (DESIGN-0.11 A6/A7/A8): header state.  ATTR_layer_group
    # writes under any export type; the draped pair only when the layer
    # can have draped (export type not aircraft/cockpit — only
    # reachable here via the §0.3 scenery switch, since a draped pair
    # without draped batches warns at parse time).  TILTED writes
    # whenever not cockpit.  COCKPIT_REGION: set cockpit_regions FIRST
    # (its update callback pads the collection to 4 entries), then
    # fill each region — XP2B's `top` is really the bottom, and width/
    # height are log2 of the pixel size (floor, min 1, max 11).
    try:
        if parsed.layer_group is not None and hasattr(layer, "layer_group"):
            layer.layer_group = parsed.layer_group[0]
            layer.layer_group_offset = int(parsed.layer_group[1])
        if (parsed.layer_group_draped is not None
                and hasattr(layer, "layer_group_draped")):
            layer.layer_group_draped = parsed.layer_group_draped[0]
            layer.layer_group_draped_offset = int(
                parsed.layer_group_draped[1])
        if hasattr(layer, "tilted"):
            layer.tilted = bool(parsed.tilted)
        if parsed.cockpit_regions and hasattr(layer, "cockpit_regions"):
            regions = list(parsed.cockpit_regions)[:4]
            layer.cockpit_regions = str(len(regions))
            for index, (left, bottom, right, top) in enumerate(regions):
                entry = layer.cockpit_region[index]
                entry.left = int(left)
                entry.top = int(bottom)  # bad name alert: top == bottom
                width = max(1, right - left)
                height = max(1, top - bottom)
                entry.width = max(1, min(11, int(math.floor(math.log2(width)))))
                entry.height = max(1, min(11, int(math.floor(math.log2(height)))))
    except Exception:
        pass
    try:
        mode_weights: Dict[str, int] = {}
        for mat_index in parsed.face_materials:
            mat_index = int(mat_index)
            if 0 <= mat_index < len(parsed.material_specs):
                mode = parsed.material_specs[mat_index].cockpit_mode
                if mode:
                    mode_weights[mode] = mode_weights.get(mode, 0) + 1
        if mode_weights and hasattr(layer, "cockpit_panel_mode"):
            mode = max(mode_weights, key=lambda key: mode_weights[key])
            layer.cockpit_panel_mode = {
                "lit_only": "cockpit_lit_only",
                "region": "cockpit_region",
            }.get(mode, "cockpit")
        elif (cockpit is not None and effective_cockpit
                and hasattr(layer, "cockpit_panel_mode")):
            # 0.8.0: auto decided cockpit from the filename/texture tier
            # (or an .acf slot), with no cockpit material to take a panel
            # mode from — the panel texture is still dynamic.
            layer.cockpit_panel_mode = "cockpit"
    except Exception:
        pass

    # 0.12.0 (B1): the LOD table — the layer holds the ranges, every
    # mesh/light/empty holds its own bucket vector (set where the
    # objects are built).  XP2B caps at 4 buckets; a 5th+ LOD was
    # warned about and dropped at parse time.
    try:
        if parsed.lods and hasattr(layer, "lods"):
            layer.lods = str(len(parsed.lods))
            for index, lod in enumerate(parsed.lods[:4]):
                entry = layer.lod[index]
                entry.near = int(lod.near)
                entry.far = int(lod.far)
        if parsed.lod_draped is not None and hasattr(layer, "lod_draped"):
            layer.lod_draped = float(parsed.lod_draped)
    except Exception:
        pass
    # 0.12.0 (C2/C3/C6/D1/D2/B4): the XP12 header state on the layer and
    # the patch root props (see xplane_patch_xp2b.py).
    try:
        rain = getattr(layer, "rain", None)
        if rain is not None:
            if (parsed.rain_scale is not None
                    and parsed.rain_scale < 1.0
                    and hasattr(rain, "rain_scale")):
                # XP2B writes RAIN_scale only when < 1.0
                # (xplane_header.py:476-574).
                rain.rain_scale = float(parsed.rain_scale)
            if parsed.thermal_texture and hasattr(rain, "thermal_texture"):
                rain.thermal_texture = parsed.thermal_texture
            if parsed.wiper_texture and hasattr(rain, "wiper_texture"):
                rain.wiper_texture = parsed.wiper_texture
            for index, (heat, toggle) in enumerate(
                    parsed.thermal_sources2[:4]):
                # The enabled flag lives on the rain settings
                # (thermal_source_N_enabled); the dataref pair lives on
                # the pointed-to struct.
                enabled = getattr(rain, f"thermal_source_{index + 1}_enabled", None)
                if enabled is not None:
                    setattr(rain, f"thermal_source_{index + 1}_enabled", True)
                prop = getattr(rain, f"thermal_source_{index + 1}", None)
                if prop is None:
                    continue
                # File value 1 (heat dataref) -> defrost_time, value 2
                # (on/off dataref) -> dataref_on_off.
                prop.defrost_time = heat
                prop.dataref_on_off = toggle
            for index, wiper in enumerate(parsed.wipers[:4]):
                enabled = getattr(rain, f"wiper_{index + 1}_enabled", None)
                if enabled is not None:
                    setattr(rain, f"wiper_{index + 1}_enabled", True)
                prop = getattr(rain, f"wiper_{index + 1}", None)
                if prop is None:
                    continue
                # WIPER_param parses to (dataref, start, end,
                # nominal_width) tuples.
                prop.dataref = wiper[0]
                prop.start = wiper[1]
                prop.end = wiper[2]
                prop.nominal_width = wiper[3]
        if parsed.rain_friction is not None:
            try:
                root_obj["xplane_rain_friction"] = str(parsed.rain_friction)
            except Exception:
                pass
        if parsed.thermal_sources:
            try:
                root_obj["xplane_thermal_source"] = json.dumps(
                    [[heat, toggle] for heat, toggle
                     in parsed.thermal_sources], separators=(",", ":"))
            except Exception:
                pass
        # LOAD_CENTER: the 4-token .pol form formats back to the OBJ
        # line; anything else is the raw string the parser kept.
        load_center_value = ""
        if parsed.load_center is not None:
            # .10g keeps the file's precision (plain :g is 6 digits and
            # would already round a longitude here); the exporter writes
            # it with its own floatToStr afterwards.
            load_center_value = " ".join(
                f"{float(v):.10g}" for v in parsed.load_center)
        elif getattr(parsed, "load_center_raw", None):
            load_center_value = str(parsed.load_center_raw)
        if load_center_value:
            try:
                root_obj["xplane_load_center"] = load_center_value
            except Exception:
                pass
    except Exception:
        pass
    try:
        if (parsed.global_luminance is not None
                and hasattr(layer, "luminance")):
            # 0.12.0 (C3): clamp to the layer's 60000 max at set time
            # (xplane_props.py:1190-1200); the file value is kept in
            # the parse record.
            layer.luminance_override = True
            layer.luminance = max(1, min(60000, int(parsed.global_luminance)))
    except Exception:
        pass
    # 0.12.0 (B4): DECAL_LIB — the layer props only accept a .dcl path
    # (anything else would make XP2B error the export); the absolute
    # source path is kept on the root for the package-decals operator.
    try:
        for index, path in enumerate(parsed.decal_libs[:2]):
            if not str(path).lower().endswith(".dcl"):
                compat_warnings.append(
                    f"DECAL_LIB '{path}' does not end in .dcl and is "
                    "not set on the layer (XPlane2Blender requires .dcl)")
                continue
            prop = f"file_decal{index + 1}"
            if hasattr(layer, prop):
                setattr(layer, prop, str(path))
            try:
                # The path as written in the file; the package-decals
                # operator resolves it against the source OBJ's folder
                # (root["xplane_source"]).
                root_obj[f"xplane_decal_lib_source{'' if index == 0 else '_2'}"] = str(path)
            except Exception:
                pass
    except Exception:
        pass
    try:
        if parsed.global_tint is not None and hasattr(layer, "tint"):
            # 0.12.0 (D2): XP2B writes GLOBAL_tint only for the
            # instanced-scenery export type (xplane_header.py:970-975),
            # which the importer never sets — the props are set so the
            # data survives in the .blend, and this warning says the
            # re-export will not carry the line.
            layer.tint = True
            if hasattr(layer, "tint_albedo"):
                layer.tint_albedo = parsed.global_tint[0]
            if hasattr(layer, "tint_emissive"):
                layer.tint_emissive = parsed.global_tint[1]
            compat_warnings.append(
                "GLOBAL_tint is set on the layer but XPlane2Blender "
                "writes it only for instanced-scenery exports, so the "
                "re-export does not carry the line")
    except Exception:
        pass
    try:
        if parsed.slope_limit is not None and hasattr(layer, "slope_limit"):
            # 0.12.0 (D1): the writer gate is `not isCockpit`, version
            # >= 1000 (xplane_header.py:982-997).
            layer.slope_limit = True
            if hasattr(layer, "slope_limit_min_pitch"):
                layer.slope_limit_min_pitch = parsed.slope_limit[0]
            if hasattr(layer, "slope_limit_max_pitch"):
                layer.slope_limit_max_pitch = parsed.slope_limit[1]
            if hasattr(layer, "slope_limit_min_roll"):
                layer.slope_limit_min_roll = parsed.slope_limit[2]
            if hasattr(layer, "slope_limit_max_roll"):
                layer.slope_limit_max_roll = parsed.slope_limit[3]
        if parsed.require_surface and hasattr(layer, "require_surface"):
            layer.require_surface = parsed.require_surface
    except Exception:
        pass
    # 0.12.0 (§0.1): the minimum scene version for the features present
    # in this file — raise, never lower, and say so in the report.
    try:
        min_version = 0
        reasons = []
        if parsed.landing_gears:
            min_version = max(min_version, 1220)
            reasons.append("ATTR_landing_gear")
        if parsed.decal_libs:
            min_version = max(min_version, 1210)
            reasons.append("DECAL_LIB")
        if parsed.load_center is not None or parsed.rain_friction is not None:
            min_version = max(min_version, 1210)
            reasons.append("LOAD_CENTER/RAIN_friction")
        if parsed.thermal_sources2:
            min_version = max(min_version, 1210)
            reasons.append("THERMAL_source2")
        if (parsed.rain_scale is not None or parsed.thermal_sources
                or parsed.wipers or parsed.thermal_texture
                or parsed.global_luminance is not None
                or any(getattr(spec, "hud_glass", False)
                       for spec in parsed.material_specs)
                or any(getattr(spec, "cockpit_luminance", None) is not None
                       for spec in parsed.material_specs)
                or any(getattr(spec, "map_normal_texture", None)
                       or getattr(spec, "material_gloss_texture", None)
                       or getattr(spec, "gloss_texture", None)
                       for spec in parsed.material_specs)):
            min_version = max(min_version, 1200)
            reasons.append("XP12 feature (hud_glass/luminance/RAIN/WIPER/"
                           "TEXTURE_MAP)")
        if min_version:
            scene = bpy.context.scene
            try:
                current = int(scene.xplane.version)
            except Exception:
                current = 0
            if current < min_version:
                scene.xplane.version = str(min_version)
                compat_warnings.append(
                    f"scene version raised to {min_version} for "
                    + ", ".join(reasons))
    except Exception:
        pass
    # 0.12.0 (B2): the bundled XP2B patch must be live at EXPORT time,
    # not just at import time — apply it here too (idempotent) and
    # record the status on the root.
    try:
        root_obj["xplane_patch_xp2b"] = _ensure_xp2b_patch()
    except Exception:
        pass
    # 0.12.1 (Fix A): mirror the layer onto the OBJ's collections so the
    # XPlane2Blender Scene panel shows the same textures as the object
    # layer, then read the texture fields back — if any came out empty
    # while the OBJ declared the texture, say so loudly instead of
    # leaving the user to discover an empty panel.
    mirrored = _mirror_layer_to_collections(
        root_obj, layer, warnings=compat_warnings)
    try:
        expected = {
            "texture": textures["base_texture"],
            "texture_lit": textures["lit_texture"],
            "texture_normal": ("" if (map_normal or material_gloss or gloss)
                               else textures["normal_texture"]),
            "texture_map_normal": map_normal,
            "texture_map_material_gloss": material_gloss,
            "texture_map_gloss": gloss,
        }
        layers_to_check = [("object layer", layer)]
        for coll in mirrored:
            try:
                layers_to_check.append(
                    (f"collection '{coll.name}'", coll.xplane.layer))
            except Exception as exc:  # noqa: BLE001 - layer unreadable
                compat_warnings.append(
                    f"export layer of collection '{coll.name}' could not "
                    f"be read back: {exc}")
        for label, check_layer in layers_to_check:
            for field, want in expected.items():
                if not want:
                    continue
                try:
                    got = getattr(check_layer, field, "")
                except Exception:
                    got = ""
                if got != want:
                    compat_warnings.append(
                        f"layer field '{field}' on the {label} should be "
                        f"'{want}' but reads '{got}' after import")
    except Exception as exc:  # noqa: BLE001 - read-back must not fail import
        compat_warnings.append(f"layer texture read-back failed: {exc}")
    try:
        if compat_warnings:
            root_obj["xplane_export_compatibility_warnings"] = json.dumps(
                compat_warnings, separators=(",", ":"))
    except Exception:
        pass

    applied = True
    for spec, mat in zip(parsed.material_specs, materials):
        if not _configure_material_for_xp2b(mat, spec):
            applied = False
        # 0.14.0 (DESIGN-invisible.md): paint no-draw /
        # camera-collision materials for the viewport — viewport-only
        # fields, never the xplane.* switches, never hidden, never a
        # drawn material.
        _paint_invisible_material(mat, spec)
    return True, applied


def _dominant_material_order(face_mats, n_materials: int):
    """Put the most used material in slot 0 (XPlane2Blender reads slot 0)."""
    order = list(range(n_materials))
    if n_materials <= 1:
        return order, face_mats
    counts = [0] * n_materials
    for mat_index in face_mats:
        mat_index = int(mat_index)
        if 0 <= mat_index < n_materials:
            counts[mat_index] += 1
    dominant = max(range(n_materials), key=lambda i: (counts[i], -i))
    order = [dominant] + [i for i in order if i != dominant]
    remap = [0] * n_materials
    for new_index, old_index in enumerate(order):
        remap[old_index] = new_index
    return order, array("I", (remap[int(mat_index)] for mat_index in face_mats))


def _rig_empty_sizes(parsed: ParsedObj) -> Tuple[float, float]:
    """Display sizes for rig Empties, scaled to the imported object.

    The old fixed 0.07 m controls were invisible on metre-scale aircraft
    (a 10 m fuselage makes a 7 cm axes glyph disappear).  Size the
    controls from the object's bounding-box diagonal, clamped so small
    parts stay findable and large aircraft do not get giant glyphs:
    controls 0.15-0.50 m, root 0.30-0.80 m.
    """
    lo, hi = parsed.bounds
    diagonal = math.sqrt(sum((hi[i] - lo[i]) ** 2 for i in range(3)))
    if diagonal <= 0.0:
        return 0.25, 0.5
    control = min(max(diagonal * 0.04, 0.15), 0.5)
    root = min(max(diagonal * 0.06, 0.3), 0.8)
    return control, root


def _validate_rig_empties(node_objects, *, xp2b: bool) -> List[str]:
    """Check the rig just built for edits that would break re-export.

    For each animated Empty: it must have an Action, its transform curves
    and its dataref curve (when export compatibility is on) must share the
    same whole frames, and its stored ``xplane_keys`` must parse.  Returns
    a list of human-readable warnings (empty when the rig is consistent).
    This is a diagnostic only; it never changes the rig.
    """
    warnings: List[str] = []
    for empty in node_objects.values():
        name = empty.name
        if empty.get("xplane_node_kind") == "visibility":
            # Visibility Empties have no Action by design; they must carry
            # show/hide datarefs (with no value F-curve) instead.
            if xp2b:
                datarefs = getattr(empty.xplane, "datarefs", None)
                if datarefs is None or len(datarefs) == 0:
                    warnings.append(f"{name}: visibility Empty has no show/hide datarefs")
            try:
                json.loads(empty.get("xplane_keys", "[]"))
            except Exception:
                warnings.append(f"{name}: xplane_keys is not valid JSON")
            continue
        action = empty.animation_data.action if empty.animation_data else None
        if action is None:
            warnings.append(f"{name}: no Action")
            continue
        curves: Dict[str, set] = {}
        for fcurve in action.fcurves:
            frames = {round(float(point.co[0])) for point in fcurve.keyframe_points}
            curves.setdefault(fcurve.data_path, set()).update(frames)
        transform_frames = set()
        for path, frames in curves.items():
            if path in ("rotation_axis_angle", "location"):
                transform_frames.update(frames)
        dataref_frames = set()
        for path, frames in curves.items():
            if path.startswith("xplane.datarefs"):
                dataref_frames.update(frames)
        if xp2b and not dataref_frames:
            warnings.append(f"{name}: no dataref F-curve (export compatibility on)")
        elif xp2b:
            # 0.10.0: extra transform frames are allowed only when they
            # are recorded domain-edge preview frames (see
            # _preview_points): the node sweeps the shared domain past its
            # own keys, and the exporter never samples those frames.
            # Anything else is still a mismatch.
            try:
                edge_frames = {
                    round(float(f))
                    for f in json.loads(
                        empty.get("xplane_preview_edge_frames", "[]"))
                }
            except Exception:
                edge_frames = set()
            if dataref_frames != (transform_frames - {0} - edge_frames):
                # Frame 0 is the native rest pose and intentionally has no
                # dataref key; every other transform frame needs one.
                warnings.append(
                    f"{name}: dataref frames {sorted(dataref_frames)} do not match "
                    f"transform frames {sorted(transform_frames - {0})}"
                )
        try:
            json.loads(empty.get("xplane_keys", "[]"))
        except Exception:
            warnings.append(f"{name}: xplane_keys is not valid JSON")
    return warnings


# ---------------------------------------------------------------------------
# Manipulators (0.7.0)
# ---------------------------------------------------------------------------

# XPlane2Blender manipulator cursor enum (xplane_constants.py:184-202).
_MANIP_CURSORS = frozenset((
    "four_arrows", "hand", "button",
    "rotate_small", "rotate_small_left", "rotate_small_right",
    "rotate_medium", "rotate_medium_left", "rotate_medium_right",
    "rotate_large", "rotate_large_left", "rotate_large_right",
    "up_down", "down", "up", "left_right", "left", "right", "arrow",
))


def _manip_float(params, index, default=0.0):
    if index < len(params):
        try:
            return float(params[index])
        except (TypeError, ValueError):
            return default
    return default


def _manip_str(params, index, default=""):
    if index < len(params):
        value = params[index]
        return value if isinstance(value, str) else str(value)
    return default


def _manip_tooltip(params, start):
    return " ".join(str(p) for p in params[start:]) if start < len(params) else ""


def _blender_to_xp_vec(v):
    """Blender-space vector to X-Plane space: the inverse of C (x, y, z)
    -> (x, -z, y), i.e. (x, y, z) -> (x, z, -y)."""
    return (v[0], v[2], -v[1])


def _strip_clamping_entries(entries):
    """Entries [(dataref value, output), ...] in key order, without leading
    and trailing entries whose (5-decimal rounded) output equals the
    neighbour's — the same rule XPlane2Blender's filter_clamping_keyframes
    applies to the keyframe table (which is built from the dataref curve,
    so it holds exactly the file's keys)."""
    def rounded(output):
        if isinstance(output, (tuple, list)):
            return tuple(round(float(c), 5) for c in output)
        return round(float(output), 5)
    start = 0
    while start + 1 < len(entries) and rounded(entries[start][1]) == rounded(entries[start + 1][1]):
        start += 1
    end = len(entries)
    while end - 1 > start and rounded(entries[end - 1][1]) == rounded(entries[end - 2][1]):
        end -= 1
    return entries[start:end]


def _keyed_chain(nodes, carrier):
    """Keyed ancestors of a bucket carrier, nearest first.

    Visibility nodes are skipped (their datarefs are show/hide, not
    transform), exactly like the exporter's walk up from the mesh bone.
    """
    chain = []
    index = carrier
    while index is not None:
        node = nodes[index]
        if node.kind in ("keyed_trans", "keyed_rot"):
            chain.append((index, node))
        index = node.parent
    return chain


def _drag_axis_derived(node, info):
    """Derived drag-axis numbers for a keyed_trans node.

    Returns (axis_xp, axis_blender, v_min, v_max, dataref) or None when the
    node cannot drive a derived drag_axis (not exactly 2 non-clamping
    keys).  The axis is the raw displacement vector in X-Plane space — NOT
    normalised — the same formula the exporter uses:
    vec_b_to_x(kf1.location - kf0.location).
    """
    keys = _strip_clamping_entries([(v, tuple(out)) for v, out in node.keys])
    if len(keys) != 2:
        return None
    (v0, o0), (v1, o1) = keys[0], keys[-1]
    dv = tuple(a - b for a, b in zip(o1, o0))
    axis_b = info["R"] @ Vector(xp_to_blender_vec(dv[0], dv[1], dv[2]))
    return _blender_to_xp_vec(axis_b), axis_b, float(v0), float(v1), node.dataref


def _drag_rotate_derived(node, info, node_xform, node_index,
                         detent_node=None, detent_info=None):
    """Derived drag-rotate numbers for a keyed_rot node.

    Returns a dict with pivot/axis (X-Plane space), the endpoint angles and
    dataref values, lift and dataref2, or None when the node cannot drive a
    derived drag_rotate (fewer than 2 non-clamping keys, or a detent bone
    without exactly 2 non-clamping keys).  The pivot is the rotation bone's
    rest world position; the angles/values are the first/last non-clamping
    keys of the file's key table.
    """
    keys = _strip_clamping_entries([(v, float(out[0])) for v, out in node.keys])
    if len(keys) < 2:
        return None
    # Rotation keyframes must be ordered (ascending or descending dataref
    # values); the exporter rejects an unordered table.
    values = [v for v, _ in node.keys]
    if values != sorted(values) and values != sorted(values, reverse=True):
        return None
    (v0, a0), (v1, a1) = keys[0], keys[-1]
    pivot_b = Vector((node_xform[node_index][3], node_xform[node_index][7],
                      node_xform[node_index][11]))
    lift = 0.0
    dataref2 = "none"
    if detent_node is not None:
        dkeys = _strip_clamping_entries(
            [(v, tuple(out)) for v, out in detent_node.keys])
        if len(dkeys) != 2:
            return None
        (dv0, do0), (dv1, do1) = dkeys[0], dkeys[-1]
        ddv = tuple(a - b for a, b in zip(do1, do0))
        lift_vec = detent_info["R"] @ Vector(
            xp_to_blender_vec(ddv[0], ddv[1], ddv[2]))
        lift = float(lift_vec.length)
        dataref2 = detent_node.dataref
    return {
        "pivot": _blender_to_xp_vec(pivot_b),
        "axis": _blender_to_xp_vec(info["axis"]),
        "angle1": float(a0), "angle2": float(a1),
        "v1_min": float(v0), "v1_max": float(v1),
        "lift": lift, "v2_min": 0.0, "v2_max": lift,
        "dataref1": node.dataref, "dataref2": dataref2,
    }


def _apply_manipulator_verbatim(obj, manip, warnings):
    """Carry a manipulator back as raw attribute lines (DESIGN-0.7.md §4.5).

    Used when there is no typed XPlane2Blender equivalent (``device``,
    unknown type) or the rig disagrees with the file's line beyond the
    derivation tolerances.  ``manip.enabled`` stays False so the exporter
    does not also write a typed line; the raw lines are written verbatim
    from ``obj.xplane.customAttributes`` before TRIS.  Note XPlane2Blender
    merges same-name attributes into one entry (written as one line per
    value, in value order), so companion lines after the manip line in the
    source end up grouped with the ones before it — all lines survive,
    only their relative grouping changes.
    """
    mp = obj.xplane.manip
    mp.enabled = False
    try:
        collection = obj.xplane.customAttributes
        for raw in manip.raw_lines:
            parts = raw.split(None, 1)
            item = collection.add()
            item.name = parts[0]
            item.value = parts[1] if len(parts) > 1 else ""
    except Exception:
        pass
    warnings.append(
        f"manipulator '{manip.type}' on '{obj.name}' carried verbatim "
        "(no typed equivalent or rig disagreement)")
    return "verbatim"


def _apply_manipulator(obj, manip, nodes, rig_info, node_xform, carrier, warnings):
    """Set ``obj.xplane.manip`` from a parsed Manipulator record.

    Returns the XPlane2Blender type applied, or "verbatim" for the
    custom-attribute fallback.  Derived types (drag_axis, drag_rotate and
    their detent variants) are only typed-mapped when the rig can reproduce
    the file's line: the drag/rotation bone must have the right key counts
    and the file's numbers must match the bone-derived numbers within the
    DESIGN-0.7.md §4.3/§4.4 tolerances.  Anything else falls back to the
    verbatim carry so the export stays exact instead of silently changing
    the manipulator.
    """
    if not (hasattr(obj, "xplane") and hasattr(obj.xplane, "manip")):
        return "unavailable"
    mp = obj.xplane.manip
    params = manip.params
    # Verbatim manipulators (device / unknown type) have no cursor to
    # validate: params[0] is the device name, not a cursor word.
    if manip.verbatim:
        return _apply_manipulator_verbatim(obj, manip, warnings)
    cursor = _manip_str(params, 0, "hand")
    if cursor not in _MANIP_CURSORS:
        warnings.append(
            f"manipulator '{manip.type}' on '{obj.name}': unknown cursor "
            f"'{cursor}', using 'hand'")
        cursor = "hand"

    chain = _keyed_chain(nodes, carrier)
    mp.cursor = cursor
    mp.enabled = True

    # --- derived drag_axis / drag_axis_detent ---------------------------
    if manip.type == "drag_axis":
        if not chain or chain[0][1].kind != "keyed_trans":
            return _apply_manipulator_verbatim(obj, manip, warnings)
        if manip.detented:
            # Detent bone (nearest) + drag bone (next up), both
            # translation-only with exactly 2 non-clamping keys, orthogonal.
            if len(chain) < 2 or chain[1][1].kind != "keyed_trans":
                return _apply_manipulator_verbatim(obj, manip, warnings)
            if not manip.detent_ranges:
                return _apply_manipulator_verbatim(obj, manip, warnings)
            detent_idx, detent_node = chain[0]
            drag_idx, drag_node = chain[1]
            detent = _drag_axis_derived(detent_node, rig_info[detent_idx])
            drag = _drag_axis_derived(drag_node, rig_info[drag_idx])
            if detent is None or drag is None:
                return _apply_manipulator_verbatim(obj, manip, warnings)
            # The two translation animations must be orthogonal (the
            # exporter rejects a detent along the drag axis).
            if abs(detent[1].dot(drag[1])) > 0.01:
                return _apply_manipulator_verbatim(obj, manip, warnings)
            # The file's drag axis and detent axis must match the rig.
            file_axis = (_manip_float(params, 1), _manip_float(params, 2),
                         _manip_float(params, 3))
            file_detent = manip.detent_axis
            if file_detent is None or len(file_detent) < 6:
                return _apply_manipulator_verbatim(obj, manip, warnings)
            if (any(abs(a - b) > 1e-4 for a, b in zip(file_axis, drag[0]))
                    or any(abs(a - b) > 1e-4 for a, b in zip(file_detent[:3], detent[0]))
                    or abs(_manip_float(params, 4) - drag[2]) > 1e-3
                    or abs(_manip_float(params, 5) - drag[3]) > 1e-3
                    or _manip_str(params, 6) != drag[4]
                    or abs(float(file_detent[3]) - detent[2]) > 1e-3
                    or abs(float(file_detent[4]) - detent[3]) > 1e-3
                    or str(file_detent[5]) != detent[4]):
                return _apply_manipulator_verbatim(obj, manip, warnings)
            mp.type = "drag_axis_detent"
            mp.autodetect_datarefs = True
            mp.autodetect_settings_opt_in = True
            mp.dataref1 = drag[4]
            mp.tooltip = _manip_tooltip(params, 7)
        else:
            drag_idx, drag_node = chain[0]
            drag = _drag_axis_derived(drag_node, rig_info[drag_idx])
            if drag is None:
                return _apply_manipulator_verbatim(obj, manip, warnings)
            file_axis = (_manip_float(params, 1), _manip_float(params, 2),
                         _manip_float(params, 3))
            if (any(abs(a - b) > 1e-4 for a, b in zip(file_axis, drag[0]))
                    or abs(_manip_float(params, 4) - drag[2]) > 1e-3
                    or abs(_manip_float(params, 5) - drag[3]) > 1e-3
                    or _manip_str(params, 6) != drag[4]):
                return _apply_manipulator_verbatim(obj, manip, warnings)
            mp.type = "drag_axis"
            mp.autodetect_datarefs = True
            mp.autodetect_settings_opt_in = True
            mp.dataref1 = drag[4]
            mp.tooltip = _manip_tooltip(params, 7)
        for start, end, height in manip.detent_ranges:
            item = mp.axis_detent_ranges.add()
            item.start = float(start)
            item.end = float(end)
            item.height = float(height)
        if manip.wheel_delta is not None:
            mp.wheel_delta = float(manip.wheel_delta)
        return mp.type

    # --- derived drag_rotate / drag_rotate_detent -----------------------
    if manip.type == "drag_rotate":
        if not chain:
            return _apply_manipulator_verbatim(obj, manip, warnings)
        if chain[0][1].kind == "keyed_rot":
            rot_idx, rot_node = chain[0]
            derived = _drag_rotate_derived(rot_node, rig_info[rot_idx],
                                           node_xform, rot_idx)
            detent = False
        elif (chain[0][1].kind == "keyed_trans" and len(chain) > 1
                and chain[1][1].kind == "keyed_rot"
                and manip.detent_ranges):
            detent_idx, detent_node = chain[0]
            rot_idx, rot_node = chain[1]
            derived = _drag_rotate_derived(rot_node, rig_info[rot_idx],
                                           node_xform, rot_idx,
                                           detent_node, rig_info[detent_idx])
            detent = True
        else:
            return _apply_manipulator_verbatim(obj, manip, warnings)
        if derived is None:
            return _apply_manipulator_verbatim(obj, manip, warnings)
        # Compare the file's line with the bone-derived numbers (DESIGN
        # §4.4 tolerances: value range 1e-3, axis x angle pairs 0.02,
        # lift 1e-3, pivot 1e-3).
        file_pivot = (_manip_float(params, 1), _manip_float(params, 2),
                      _manip_float(params, 3))
        file_axis = (_manip_float(params, 4), _manip_float(params, 5),
                     _manip_float(params, 6))
        file_a1, file_a2 = _manip_float(params, 7), _manip_float(params, 8)
        file_lift = _manip_float(params, 9)
        if (any(abs(a - b) > 1e-3 for a, b in zip(file_pivot, derived["pivot"]))
                or any(abs(a * file_a1 - b * derived["angle1"]) > 0.02
                       for a, b in zip(file_axis, derived["axis"]))
                or any(abs(a * file_a2 - b * derived["angle2"]) > 0.02
                       for a, b in zip(file_axis, derived["axis"]))
                or abs(file_lift - derived["lift"]) > 1e-3
                or abs(_manip_float(params, 10) - derived["v1_min"]) > 1e-3
                or abs(_manip_float(params, 11) - derived["v1_max"]) > 1e-3
                or abs(_manip_float(params, 12) - derived["v2_min"]) > 1e-3
                or abs(_manip_float(params, 13) - derived["v2_max"]) > 1e-3
                or _manip_str(params, 14) != derived["dataref1"]
                or _manip_str(params, 15) != derived["dataref2"]):
            return _apply_manipulator_verbatim(obj, manip, warnings)
        mp.type = "drag_rotate_detent" if detent else "drag_rotate"
        mp.autodetect_datarefs = True
        mp.dataref1 = derived["dataref1"]
        mp.dataref2 = derived["dataref2"]
        mp.tooltip = _manip_tooltip(params, 16)
        for start, end, height in manip.detent_ranges:
            item = mp.axis_detent_ranges.add()
            item.start = float(start)
            item.end = float(end)
            item.height = float(height)
        if manip.wheel_delta is not None:
            mp.wheel_delta = float(manip.wheel_delta)
        return mp.type

    # --- simple types: copy the parameter tuple -------------------------
    mp.tooltip = ""
    if manip.type == "drag_xy":
        mp.type = "drag_xy"
        mp.dx = _manip_float(params, 1)
        mp.dy = _manip_float(params, 2)
        mp.v1_min = _manip_float(params, 3)
        mp.v1_max = _manip_float(params, 4)
        mp.v2_min = _manip_float(params, 5)
        mp.v2_max = _manip_float(params, 6)
        mp.dataref1 = _manip_str(params, 7)
        mp.dataref2 = _manip_str(params, 8)
        mp.tooltip = _manip_tooltip(params, 9)
    elif manip.type == "drag_axis_pix":
        mp.type = "drag_axis_pix"
        mp.dx = _manip_float(params, 1)
        mp.step = _manip_float(params, 2)
        mp.exp = _manip_float(params, 3)
        mp.v1 = _manip_float(params, 4)
        mp.v2 = _manip_float(params, 5)
        mp.dataref1 = _manip_str(params, 6)
        mp.tooltip = _manip_tooltip(params, 7)
    elif manip.type == "command":
        mp.type = "command"
        mp.command = _manip_str(params, 1)
        mp.tooltip = _manip_tooltip(params, 2)
    elif manip.type == "command_axis":
        mp.type = "command_axis"
        mp.dx = _manip_float(params, 1)
        mp.dy = _manip_float(params, 2)
        mp.dz = _manip_float(params, 3)
        mp.positive_command = _manip_str(params, 4)
        mp.negative_command = _manip_str(params, 5)
        mp.tooltip = _manip_tooltip(params, 6)
    elif manip.type in ("command_knob", "command_switch_up_down",
                        "command_switch_left_right"):
        mp.type = manip.type
        mp.positive_command = _manip_str(params, 1)
        mp.negative_command = _manip_str(params, 2)
        mp.tooltip = _manip_tooltip(params, 3)
    elif manip.type in ("command_knob2", "command_switch_up_down2",
                        "command_switch_left_right2"):
        mp.type = manip.type
        mp.command = _manip_str(params, 1)
        mp.tooltip = _manip_tooltip(params, 2)
    elif manip.type == "push":
        mp.type = "push"
        mp.v_down = _manip_float(params, 1)
        mp.v_up = _manip_float(params, 2)
        mp.dataref1 = _manip_str(params, 3)
        mp.tooltip = _manip_tooltip(params, 4)
    elif manip.type == "radio":
        mp.type = "radio"
        mp.v_down = _manip_float(params, 1)
        mp.dataref1 = _manip_str(params, 2)
        mp.tooltip = _manip_tooltip(params, 3)
    elif manip.type == "toggle":
        mp.type = "toggle"
        mp.v_on = _manip_float(params, 1)
        mp.v_off = _manip_float(params, 2)
        mp.dataref1 = _manip_str(params, 3)
        mp.tooltip = _manip_tooltip(params, 4)
    elif manip.type in ("delta", "wrap"):
        mp.type = manip.type
        mp.v_down = _manip_float(params, 1)
        mp.v_hold = _manip_float(params, 2)
        mp.v1_min = _manip_float(params, 3)
        mp.v1_max = _manip_float(params, 4)
        mp.dataref1 = _manip_str(params, 5)
        mp.tooltip = _manip_tooltip(params, 6)
    elif manip.type in ("axis_knob", "axis_switch_up_down",
                        "axis_switch_left_right"):
        mp.type = manip.type
        mp.v1 = _manip_float(params, 1)
        mp.v2 = _manip_float(params, 2)
        mp.click_step = _manip_float(params, 3)
        mp.hold_step = _manip_float(params, 4)
        mp.dataref1 = _manip_str(params, 5)
        mp.tooltip = _manip_tooltip(params, 6)
    elif manip.type == "noop":
        mp.type = "noop"
        # 0.14.0 (C6): XPlane2Blender writes ATTR_manip_noop with no
        # parameters (value=()), dropping the file's cursor ("none" in
        # the SF50 cockpit).  Keep it on the object; the P12 patch hook
        # writes it back at export.  A bare source noop stores nothing
        # and re-exports bare.
        if manip.params:
            try:
                obj["xplane_manip_noop_cursor"] = str(manip.params[0])
            except Exception:
                pass
    else:
        # Typed in the parser but with no branch above: never drop it.
        return _apply_manipulator_verbatim(obj, manip, warnings)
    if manip.wheel_delta is not None:
        mp.wheel_delta = float(manip.wheel_delta)
    return mp.type


def _apply_light_level(obj, level):
    """Set the object-level ATTR_light_level on a bucket mesh (0.7.0).

    The light level is per-batch state in the file (the line immediately
    before the TRIS it applies to), and the exporter writes exactly one
    light level per mesh object — so the bucket split by light level is
    what preserves all 40 KingAir annunciator levels.  The object copy
    wins over the material copy in the exporter, so no material-level
    light level is set.  ``brightness`` (nits) is only written when
    photometric is on and the scene version is >= 1200 (the default is
    1220), so a brightness from the file implies photometric.
    """
    if not (hasattr(obj, "xplane") and hasattr(obj.xplane, "lightLevel")):
        return False
    xp = obj.xplane
    try:
        xp.lightLevel = True
        xp.lightLevel_v1 = float(level.v1)
        xp.lightLevel_v2 = float(level.v2)
        xp.lightLevel_dataref = level.dataref
        if level.brightness is not None:
            xp.lightLevel_photometric = True
            xp.lightLevel_brightness = int(level.brightness)
    except Exception:
        return False
    return True


# ---------------------------------------------------------------------------
# Lights (0.7.0)
# ---------------------------------------------------------------------------

# Parser LightRecord.kind -> XPlane2Blender data.xplane.type value.
_LIGHT_XP_TYPES = {
    "param": "param",
    "named": "named",
    "custom": "custom",
    "spill_custom": "light_spill_custom",
    "vlight": "default",
}


def _load_light_param_defs():
    """LIGHT_PARAM_DEF column lists from XPlane2Blender's lights.txt.

    Returns {} when XPlane2Blender is not registered.  No aim is applied
    then — the lights are POINT lights, so the exporter never autocorrects;
    the aim only matters if the user later changes a light to SPOT.
    """
    try:
        import io_xplane2blender as xp
        lights_txt = os.path.join(
            os.path.dirname(xp.__file__), "resources", "lights.txt")
        defs = {}
        with open(lights_txt, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) >= 4 and parts[0] == "LIGHT_PARAM_DEF":
                    # LIGHT_PARAM_DEF <name> <count> <col1> <col2> ...
                    defs[parts[1]] = parts[3:]
        return defs
    except Exception:
        return {}


def _light_param_direction(name, params, light_param_defs):
    """Direction (X-Plane space) of a param light, from its params text.

    The LIGHT_PARAM_DEF column list names the parameters; the DX/DY/DZ
    columns give the direction.  Returns None when the name has no def,
    the def has no DX/DY/DZ, the params are too short, or the direction
    is (0, 0, 0).
    """
    columns = light_param_defs.get(name)
    if not columns:
        return None
    try:
        dx_i = columns.index("DX")
        dy_i = columns.index("DY")
        dz_i = columns.index("DZ")
    except ValueError:
        return None
    values = params.split()
    if max(dx_i, dy_i, dz_i) >= len(values):
        return None
    try:
        direction = (float(values[dx_i]), float(values[dy_i]), float(values[dz_i]))
    except ValueError:
        return None
    if sum(c * c for c in direction) <= 0.0:
        return None
    return direction


def _bake_light_direction(nodes, record, columns, params, direction):
    """Express DX/DY/DZ in the same baked axes as the exported position.

    XP2B emits parameter text literally. Static rotations are folded into
    geometry and animation axes, including across visibility carriers.
    Keyed rotations still run in the simulator and must only apply once.
    """
    index = record.node
    rotated = direction
    while index is not None and 0 <= index < len(nodes):
        node = nodes[index]
        if node.kind == "static" and node.static_matrix is not None:
            matrix = node.static_matrix
            rotated = tuple(
                sum(matrix[row + j] * rotated[j] for j in range(3))
                for row in (0, 4, 8)
            )
        index = node.parent
    if math.dist(rotated, direction) < 1e-10:
        return params, direction
    tokens = params.split()
    for axis, value in zip(("DX", "DY", "DZ"), rotated):
        tokens[columns.index(axis)] = format(value, ".10g")
    return " ".join(tokens), rotated


def _named_light_direction(name):
    """Direction (X-Plane space) of a LIGHT_NAMED, from XP2B's own
    lights.txt parser (0.11.0, DESIGN-0.11 A13).

    ``get_parsed_light(name).best_overload()`` returns exactly the
    record XP2B's ``write()`` reads (``record_completed`` with DX/DY/DZ
    and ``is_omni()``), so the aim matches the autocorrect check.  None
    when XP2B is not registered (no exporter, no autocorrect), the name
    is unknown, is a known LIGHT_PARAM_DEF (warned about elsewhere),
    is omni, or has no fixed DXYZ.  A lookup failure degrades to the
    0.10.0 warn-only behaviour, never an exception.
    """
    if not _xp2b_available():
        return None
    try:
        from io_xplane2blender.xplane_utils import xplane_lights_txt_parser
        parsed_light = xplane_lights_txt_parser.get_parsed_light(name)
    except Exception:
        return None
    try:
        if parsed_light.light_param_def:
            return None
        record = parsed_light.best_overload()
        try:
            if record.is_omni():
                return None
        except ValueError:
            pass
        direction = (float(record["DX"]), float(record["DY"]),
                     float(record["DZ"]))
    except (KeyError, TypeError, ValueError):
        return None
    if sum(c * c for c in direction) <= 0.0:
        return None
    return direction


def _matrix4_from_xform12(values):
    return Matrix((
        (values[0], values[1], values[2], values[3]),
        (values[4], values[5], values[6], values[7]),
        (values[8], values[9], values[10], values[11]),
        (0.0, 0.0, 0.0, 1.0),
    ))


def _node_stack_rotation_blender(parsed, node_index):
    """Rest-pose world rotation of an anim-tree node, in Blender space.

    0.14.0 (GEAR/EMITTER/MAGNET): the rotation part of the parser's
    node-tree world matrix at rest, converted XP -> Blender.  The node
    tree is the file's own frame stack: the orientation X-Plane reads
    for ATTR_landing_gear / MAGNET / EMITTER lines is this stack
    rotation composed with the line's (phi, theta, psi) angles (OBJ8
    spec: "All further geometry commands are affected by the animation
    commands between this ANIM_begin and the command").  The local
    matrices follow the parser's own conventions (static nodes carry
    their static matrix, keyed_rot nodes their rest angle,
    keyed_trans/root/visibility nodes no rotation); the product is
    validated exact against the parser's world positions for gears
    and emitters.
    """
    nodes = parsed.anim_nodes
    chain = []
    idx = node_index
    while idx is not None and 0 <= idx < len(nodes):
        chain.append(idx)
        idx = nodes[idx].parent
    m = IDENTITY
    for idx in reversed(chain):
        node = nodes[idx]
        if node.kind == "static":
            local = (node.static_matrix
                     if node.static_matrix is not None else IDENTITY)
        elif node.kind == "keyed_rot":
            local = mat_rotation(node.axis, node.rest_scalar)
        else:
            local = IDENTITY
        m = mat_mul(m, local)
    return _matrix_from_rows(mat_to_blender(m)).to_3x3()


def _attached_rotation_correction(parsed, node_index, parent_matrix,
                                  root_rest_matrix):
    """Rotation to compose into an attached record's local euler.

    0.14.0 (GEAR/EMITTER/MAGNET): XPlane2Blender writes an attached
    record (wheel / magnet / emitter) from the bake matrix relative
    to its anchor bone, and backs the bone's own static rotation out
    of the anchor's post-animation matrix — but only when the bone
    carries that rotation (xplane_bone.py: getPostAnimationMatrix
    backs out the rotation only for bones NOT dataref-animated for
    rotation).  A keyed_rot carrier does NOT carry the statics folded
    into its axis (the rig folds them into the bone's AXIS instead),
    so without a correction the re-exported line loses them and
    X-Plane reads the record rotated by the folded statics: ~90 deg
    for the A330/SF-50 nose-gear wheels, ~180 deg about X for the
    737 particle emitters.  The correction is the rotation from the
    carrier bone's frame to the file-stack frame at the record's
    node, C = R_bone^-1 @ R_root @ R_stack; composing it into the
    Empty's local rotation makes the Empty's world rotation equal
    the file-stack reading, which is what XP2B's bake then writes.
    It is the identity for keyed_trans/visibility carriers (the bone
    carries the whole static transform) and for records parented to
    the root with an identity stack, so the common case keeps the
    exact raw angles.  Returns None when the correction is the
    identity (within 1e-9).
    """
    r_stack = _node_stack_rotation_blender(parsed, node_index)
    r_bone = parent_matrix.to_3x3()
    r_root = (root_rest_matrix.to_3x3()
              if root_rest_matrix is not None else Matrix.Identity(3))
    corr = r_bone.inverted() @ r_root @ r_stack
    if max(abs(corr[i][j] - (1.0 if i == j else 0.0))
           for i in range(3) for j in range(3)) < 1e-9:
        return None
    return corr


def _magnet_verbatim_direction(parsed, magnet):
    """(phi, theta, psi) for a verbatim-carried MAGNET line (0.14.2).

    The verbatim line is written on the file root, outside any ANIM
    block, so X-Plane reads its angles in the file frame: the
    node-stack rotation at the line's node composed with the line's
    own (phi, theta, psi).  That is the same world orientation the
    native path gives the magnet Empty (see
    :func:`_attached_rotation_correction`) — only the frame differs:
    the verbatim line has no carrier bone, so no bone/root correction
    applies, just the stack itself.  Without this the line lost the
    statics folded into a keyed_rot carrier and re-exported ~90 deg
    off (magnet_verbatim.obj).  When the stack is the identity the
    raw angles come back untouched, so the common case keeps the
    exact raw numbers.
    """
    phi, theta, psi = magnet.direction
    r_stack = _node_stack_rotation_blender(parsed, magnet.node)
    if max(abs(r_stack[i][j] - (1.0 if i == j else 0.0))
           for i in range(3) for j in range(3)) < 1e-9:
        return phi, theta, psi
    raw = Euler((math.radians(theta), math.radians(psi),
                 math.radians(-phi)), "XYZ").to_matrix()
    ex, ey, ez = (r_stack @ raw).to_euler("XYZ")
    return -math.degrees(ez), math.degrees(ex), math.degrees(ey)


def _build_light_objects(parsed, node_objects, carrier_anc, node_xform,
                         active_obj, collection, warnings,
                         carrier_rest_matrices=None, root_rest_matrix=None):
    """Create Blender LIGHT objects for the parsed LIGHT_* records (0.7.0).

    Returns the list of created light objects.  Each light is parented
    under the carrier Empty of its record's node (or the rig root) with
    its local location computed from the carrier's rest world matrix, so
    the exporter writes the light at the right place under the right
    ANIM_begin.  data.xplane.* carries the export data: verbatim for
    param/named lights, decomposed for custom / spill_custom; no preview
    colour, power or cone is set — the light is a data carrier, not a
    lamp.  Malformed custom / spill_custom lines (too few parameters to
    decompose) are warned about and skipped, never exported wrong.

    0.9.0: the carrier matrix comes from ``carrier_rest_matrices``
    (the carrier Empty's actual rest world matrix) when supplied, NOT
    from ``node_xform`` (fold-only: identity for a keyed carrier whose
    static translation lives in the Empty).  Using ``node_xform``
    misplaced every light under a keyed carrier with a nonzero rest
    location by exactly that offset — the two Cessna tail lights sat
    ~6 m behind the tail and swung ±1.37 m with the rudder
    (DESIGN-0.9 §1.4 / ROOT-LIGHT-VERIFY §Q2.5).
    """
    lights = []
    if not parsed.lights:
        return lights
    light_param_defs = _load_light_param_defs()
    # 0.14.1 (Fix A): the P13-fallback warning is emitted once per
    # import, not once per photometric light (see the "param" branch).
    photometric_fallback_warned = False
    # 0.14.2 (P14): whether the spill-alpha hook is live is checked
    # once per import (see _spill_alpha_live below); the spill
    # fallback warning fires per light, as in 0.14.1, but only when
    # the hook is NOT live (when it is, the alpha is preserved and
    # there is nothing to warn about).
    _spill_alpha_hook_live = None

    def _spill_alpha_live():
        nonlocal _spill_alpha_hook_live
        if _spill_alpha_hook_live is None:
            _ensure_xp2b_patch()
            try:
                from . import xplane_patch_xp2b as _patch_mod
                _spill_alpha_hook_live = (
                    _patch_mod.spill_alpha_hook_active())
            except Exception:
                _spill_alpha_hook_live = False
        return _spill_alpha_hook_live

    warned_unknown = set()
    # 0.11.0 (A13 frame-1 aim): (light object, world aim quaternion)
    # for aimed lights whose carrier is keyed — recomputed at frame 1
    # after the loop, because XP2B evaluates direction at frame 1.
    frame1_aims = []
    # 0.12.0 (B1): identical lights that only differ by LOD collapse to
    # ONE light object whose lod vector is the union — XP2B writes a
    # light once per bucket it belongs to (xplane_commands.py:156-166),
    # so without the dedupe a light in LOD 0 and LOD 1 would be written
    # twice under the same ANIM_begin.  The key is everything the
    # exporter writes for the light: kind/name/params/colour/position/
    # carrier/static orientation.
    deduped = []
    dedupe_index = {}
    for record in parsed.lights:
        key = (record.kind, record.name, record.params,
               record.color,
               tuple(round(c, 4) for c in record.world_position_blender),
               record.node, record.static_orientation)
        slot = dedupe_index.get(key)
        if slot is None:
            dedupe_index[key] = len(deduped)
            deduped.append((record, [record.lod]))
        else:
            deduped[slot][1].append(record.lod)
    for record, record_lods in deduped:
        # Decompose custom / spill_custom params first: the Blender light
        # type (POINT vs SPOT) depends on the direction.
        blender_type = "POINT"
        aim_xp = None
        custom_fields = None
        # 0.14.1 (Fix A): the LIGHT_PARAM params actually written to
        # XP2B, and whether the "cd" suffix is kept in them (set in the
        # "param" branch below; defaults are the verbatim record).
        export_params = record.params
        keep_photometric_cd = False
        # 0.14.2 (P14): the original R G B A tokens of a custom /
        # spill_custom light, kept verbatim so the hook can restore
        # them at export time (set in the branches below).
        custom_rgba = None
        if record.kind == "custom":
            tokens = record.params.split()
            if len(tokens) < 10:
                warnings.append(
                    f"LIGHT_CUSTOM at {tuple(round(c, 3) for c in record.position)} "
                    f"has only {len(tokens)} parameters, expected 10; skipped")
                continue
            try:
                # 0.11.0 (DESIGN-0.11 A10, errata 11): the spec's 4th
                # token is ALPHA, not energy — the 0.10.0 code treated
                # it as Blender energy, so the value roundtripped
                # numerically in the wrong slot.  Lights are additive,
                # so the alpha is folded into the RGB exactly as for
                # spill lights (visually exact); Blender energy is left
                # at its default.  0.14.2 (P14): the original R G B A
                # tokens are kept verbatim (custom_rgba) and the hook
                # restores them at export time, so the re-export writes
                # the original alpha instead of the default energy;
                # without the hook the 0.14.1 behaviour applies.
                alpha = float(tokens[3])
                custom_fields = {
                    "color": (float(tokens[0]) * alpha,
                              float(tokens[1]) * alpha,
                              float(tokens[2]) * alpha),
                    "alpha": alpha,
                    "size": float(tokens[4]),
                    "uv": (float(tokens[5]), float(tokens[6]),
                           float(tokens[7]), float(tokens[8])),
                    "dataref": tokens[9],
                }
                custom_rgba = tokens[0:4]
            except ValueError:
                warnings.append(
                    f"LIGHT_CUSTOM at {tuple(round(c, 3) for c in record.position)} "
                    "has non-numeric parameters; skipped")
                continue
        elif record.kind == "spill_custom":
            tokens = record.params.split()
            if len(tokens) < 10:
                warnings.append(
                    f"LIGHT_SPILL_CUSTOM at {tuple(round(c, 3) for c in record.position)} "
                    f"has only {len(tokens)} parameters, expected 10; skipped")
                continue
            try:
                custom_fields = {
                    "color": (float(tokens[0]), float(tokens[1]), float(tokens[2])),
                    "alpha": float(tokens[3]),
                    "size": float(tokens[4]),
                    "direction": (float(tokens[5]), float(tokens[6]), float(tokens[7])),
                    "width": float(tokens[8]),
                    "dataref": tokens[9],
                }
            except ValueError:
                warnings.append(
                    f"LIGHT_SPILL_CUSTOM at {tuple(round(c, 3) for c in record.position)} "
                    "has non-numeric parameters; skipped")
                continue
            # 0.11.0 (DESIGN-0.11 A10): lights are additive, so the
            # alpha is folded into the colour (visually exact — the
            # Laminar blog: "just set alpha to 1.0 and use darker
            # colors!").  0.14.2 (P14): the original R G B A tokens are
            # kept verbatim (custom_rgba) and the hook restores them at
            # export time, so the re-export writes the original alpha
            # with the original RGB; only without the hook does it
            # write alpha 1 with dimmed RGB (0.14.1 behaviour, warned
            # about below).  Alpha 0 folds to black (0,0,0) = not
            # drawn, matching the sim.  Blender Light.color clamps to
            # 0-1, so source RGB above 1 could clamp in the preview —
            # the export is unaffected, it restores the stored tokens.
            custom_fields["color"] = tuple(
                c * custom_fields["alpha"] for c in custom_fields["color"])
            custom_rgba = tokens[0:4]
            if (abs(custom_fields["alpha"] - 1.0) > 1e-6
                    and not _spill_alpha_live()):
                warnings.append(
                    f"LIGHT_SPILL_CUSTOM at {tuple(round(c, 3) for c in record.position)} "
                    f"has alpha {custom_fields['alpha']:g} folded into colour "
                    f"{tuple(round(c, 3) for c in custom_fields['color'])}; "
                    "the re-export writes alpha 1")
            if sum(c * c for c in custom_fields["direction"]) > 0.0:
                blender_type = "SPOT"
                aim_xp = custom_fields["direction"]
        elif record.kind == "param":
            aim_xp = _light_param_direction(record.name, record.params, light_param_defs)
            # 0.14.1 (Fix A): a photometric "cd" intensity (e.g.
            # 765000cd) roundtrips verbatim ONLY when the P13 patch
            # hook is live — it strips the suffix for XP2B's own
            # float() validation at export time and the verbatim token
            # is what gets written.  When the hook is not active
            # (XPlane2Blender missing, or a future version whose
            # XPlaneLight.collect no longer matches), fall back to the
            # 0.14.0 behaviour — strip the suffix here, so the export
            # still succeeds (without the unit) instead of failing
            # outright.  No numeric value is ever changed.
            export_params = record.params
            keep_photometric_cd = False
            if getattr(record, "photometric_cd", False):
                _ensure_xp2b_patch()
                try:
                    from . import xplane_patch_xp2b as _patch_mod
                    keep_photometric_cd = (
                        _patch_mod.photometric_cd_hook_active())
                except Exception:
                    keep_photometric_cd = False
                if not keep_photometric_cd:
                    export_params = strip_photometric_suffixes(record.params)
                    # One summary warning, not one per line — a lights
                    # file can carry 54 such intensities (same rule as
                    # the parser's photometric summary warning).
                    if not photometric_fallback_warned:
                        photometric_fallback_warned = True
                        warnings.append(
                            "WARNING: photometric 'cd' intensities are "
                            "present, but the XP2B patch hook (P13) is "
                            "not active, so the suffix was stripped at "
                            "import (0.14.0 behaviour) — the re-export "
                            "writes plain intensities")
            # 0.13.0: a LIGHT_PARAM short of its LIGHT_PARAM_DEF cancels
            # the WHOLE XPlane2Blender export (xplane_light.py logs an
            # error over it and writes 0 bytes — the Level Up
            # 737_lights.obj case, one line missing its INDEX token).
            # 0.14.0: the short light is SKIPPED (not imported) so the
            # export can succeed — no parameter value is invented, and
            # the loud warning still names the file's line.  Only the
            # known-def short case is skipped; the unknown-name case
            # below stays warn-only (XP2B writes unknown names
            # verbatim).
            n_params = len(record.params.split())
            columns = light_param_defs.get(record.name) if light_param_defs else None
            if columns is not None and n_params < len(columns):
                warnings.append(
                    f"WARNING: Line {record.line_no}: LIGHT_PARAM "
                    f"'{record.name}' has only {n_params} parameter(s) "
                    f"but LIGHT_PARAM_DEF requires {len(columns)} "
                    f"({', '.join(columns)}); the light is skipped so "
                    "the export can succeed — fix the source line "
                    "(no parameter value was invented)")
                continue
            elif columns is None and n_params < 6:
                warnings.append(
                    f"WARNING: Line {record.line_no}: LIGHT_PARAM "
                    f"'{record.name}' has only {n_params} parameter(s) "
                    "and no LIGHT_PARAM_DEF is known for it (fewer than "
                    "6 is suspicious — the common def is R G B INDEX "
                    "SIZE WIDTH)")
            if aim_xp is not None:
                export_params, aim_xp = _bake_light_direction(
                    parsed.anim_nodes, record, columns, export_params, aim_xp)
            if (light_param_defs and record.name not in light_param_defs
                    and record.name not in warned_unknown):
                warned_unknown.add(record.name)
                warnings.append(
                    f"light '{record.name}' is not in XPlane2Blender's "
                    "lights.txt; no aim applied, params written verbatim")
        elif record.kind == "named":
            # 0.9.0: a LIGHT_NAMED whose name has a LIGHT_PARAM_DEF is
            # exported verbatim only while lights.txt is unloaded (the
            # headless/test state).  In the real Blender UI lights.txt
            # is loaded and XPlane2Blender logs an error and cancels
            # the ENTIRE export (0 bytes) over this name — warn loudly
            # in the import report instead of failing silently later.
            if light_param_defs and record.name in light_param_defs:
                warnings.append(
                    f"WARNING: LIGHT_NAMED '{record.name}' is also a "
                    "LIGHT_PARAM_DEF in XPlane2Blender's lights.txt — "
                    "with lights.txt loaded (the real Blender UI) "
                    "XPlane2Blender cancels the whole export over this "
                    "name; use LIGHT_PARAM for it instead")
            aim_xp = _named_light_direction(record.name)
            # 0.11.0 (DESIGN-0.11 A13): named lights get the same aim
            # as param lights — the fixed DXYZ from XP2B's own
            # lights.txt parser — so a directional named light does
            # not gain a static ANIM_rotate from autocorrect.  (A
            # POINT light never autocorrects, so the aim is harmless
            # there; it matters when the light is — or becomes — a
            # SPOT.)

        data = bpy.data.lights.new(record.name or "light", blender_type)
        obj = bpy.data.objects.new(record.name or "light", data)
        collection.objects.link(obj)

        carrier = carrier_anc[record.node] if record.node < len(carrier_anc) else None
        if carrier is not None and carrier in node_objects:
            parent = node_objects[carrier]
            # 0.9.0: the carrier Empty's actual rest matrix (see the
            # docstring).  node_xform is only the fallback for direct
            # callers that did not supply rest matrices.
            if carrier_rest_matrices is not None and carrier in carrier_rest_matrices:
                parent_matrix = carrier_rest_matrices[carrier]
            else:
                parent_matrix = _matrix4_from_xform12(node_xform[carrier])
        else:
            parent = active_obj
            parent_matrix = (root_rest_matrix if root_rest_matrix is not None
                             else Matrix.Identity(4))
        obj.parent = parent
        obj.location = parent_matrix.inverted() @ Vector(record.world_position_blender)

        if aim_xp is not None:
            # The light's forward is its local -Z.  Aim it at the
            # direction (Blender space), relative to the parent's rest
            # rotation.
            direction_b = Vector(xp_to_blender_vec(*aim_xp)).normalized()
            world_quat = Vector((0.0, 0.0, -1.0)).rotation_difference(direction_b)
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = parent_matrix.to_quaternion().inverted() @ world_quat
            if blender_type == "SPOT":
                width = custom_fields["width"] if custom_fields else 1.0
                width = max(-1.0, min(1.0, float(width)))
                data.spot_size = 2.0 * math.acos(width)
            # 0.11.0 (A13 frame-1 aim): the rest-pose aim above is
            # correct only when the carrier is unkeyed or its frame-1
            # pose equals its rest pose — XP2B evaluates the direction
            # at frame 1.  Keyed carriers are re-aimed after the loop.
            if (carrier is not None and carrier < len(parsed.anim_nodes)
                    and parsed.anim_nodes[carrier].kind
                    in ("keyed_rot", "keyed_trans")):
                frame1_aims.append((obj, world_quat))
        elif record.static_orientation is not None:
            # 0.11.0 (A13 recognition): the light sat under a
            # rotation-only static-node chain that owns no triangles
            # and exactly one light — XP2B autocorrect orientation from
            # a previous export.  Fold the chain rotation into the
            # light instead of re-emitting the static ANIM_rotate.
            orient = record.static_orientation
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = Matrix((
                tuple(orient[0:4]), tuple(orient[4:8]),
                tuple(orient[8:12]), tuple(orient[12:16]),
            )).to_quaternion()

        # Inspection props (set whether or not XPlane2Blender is
        # registered; the exporter data below needs it).
        try:
            obj["xplane_light_kind"] = record.kind
            obj["xplane_light_name"] = record.name
            obj["xplane_light_params"] = record.params
            # 0.14.1 (Fix A): marker the P13 patch hook keys off — the
            # light's params carry a photometric "cd" suffix that
            # XP2B's float() validation would reject.  Set only when
            # the hook is live and the suffix is kept (see the "param"
            # branch above); without it the hook leaves the light
            # untouched, exactly like the line/noop markers.
            if record.kind == "param" and keep_photometric_cd:
                obj["xplane_light_photometric_cd"] = True
            # 0.11.0 (A10): the original spill/custom alpha, folded
            # into data.color above (without the P14 hook the re-export
            # writes alpha 1 / the default energy in that slot).
            if record.kind == "spill_custom" and custom_fields is not None:
                obj["xplane_light_spill_alpha"] = float(custom_fields["alpha"])
            elif record.kind == "custom" and custom_fields is not None:
                obj["xplane_light_custom_alpha"] = float(custom_fields["alpha"])
            # 0.14.2 (P14): marker the hook keys off + the original
            # R G B A tokens it restores into the exported line.  Set
            # only when the hook is live and the tokens were kept (see
            # the branches above); without them the hook leaves the
            # light untouched, exactly like the photometric_cd marker.
            if (record.kind in ("custom", "spill_custom")
                    and custom_fields is not None
                    and custom_rgba is not None
                    and _spill_alpha_live()):
                obj["xplane_light_spill_rgba"] = " ".join(custom_rgba)
                obj["xplane_light_spill_alpha_exact"] = True
        except Exception:
            pass
        if parsed.lods:
            _set_lod_vector(obj, record_lods)
        if not (hasattr(obj, "xplane") and hasattr(data, "xplane")):
            lights.append(obj)
            continue
        try:
            data.xplane.type = _LIGHT_XP_TYPES.get(record.kind, "param")
            data.xplane.name = record.name
            if record.kind == "param":
                data.xplane.params = export_params
            elif record.kind == "custom" and custom_fields is not None:
                # 0.11.0 (A10): energy is NOT set from the file — the
                # 4th token is alpha (folded into data.color above);
                # Blender keeps its default energy and the re-export
                # writes that default in slot 4.
                data.color = custom_fields["color"]
                data.xplane.size = custom_fields["size"]
                data.xplane.uv = custom_fields["uv"]
                data.xplane.dataref = custom_fields["dataref"]
            elif record.kind == "spill_custom" and custom_fields is not None:
                data.color = custom_fields["color"]
                data.xplane.size = custom_fields["size"]
                data.xplane.dataref = custom_fields["dataref"]
            elif record.kind == "vlight" and record.color is not None:
                data.color = record.color
        except Exception:
            pass
        lights.append(obj)
    # 0.11.0 (A13 frame-1 aim): XP2B evaluates a directional light's
    # -Z at frame 1 (its _pre_scan_all_keyframes ends with frame_set(1)),
    # so for a light under a keyed parent whose frame-1 pose differs
    # from rest, the aim must be computed against the parent's frame-1
    # pose, not its rest pose.  Recompute those lights' local rotation
    # from the parent's frame-1 matrix_world, then restore frame 0.
    # Frame 1 holds the smallest keyed dataref value (the first frame
    # of the sweep).
    if frame1_aims:
        scene = bpy.context.scene
        try:
            scene.frame_set(1)
            bpy.context.view_layer.update()
            for light_obj, world_quat in frame1_aims:
                parent = light_obj.parent
                parent_quat = (parent.matrix_world.to_quaternion()
                               if parent is not None
                               else Matrix.Identity(4).to_quaternion())
                light_obj.rotation_mode = "QUATERNION"
                light_obj.rotation_quaternion = (
                    parent_quat.inverted() @ world_quat)
        finally:
            scene.frame_set(0)
            bpy.context.view_layer.update()
    return lights


def _build_emitter_objects(parsed, node_objects, carrier_anc, node_xform,
                           active_obj, collection,
                           carrier_rest_matrices=None, root_rest_matrix=None,
                           xp2b_path=False, fallback_reason="",
                           warnings=None):
    """Create Empties for the parsed particle EMITTERs.

    0.10.0 (PARTICLE-DESIGN §5.3): when ``xp2b_path`` is True — the file
    has a ``PARTICLE_SYSTEM`` ending in ``.pss``, the scene version is
    >= 1130, XPlane2Blender is available and export compatibility is on
    (so the layer property is set in the same import) — each emitter is
    a native Particle Emitter Empty (``special_type =
    "emitter_particle"``, ``emitter_props`` name/index, rotation from
    the line's (psi, the, phi) angles) that XPlane2Blender writes back
    as an EMITTER line.  Otherwise the 0.9.0 reference markers are
    created (small SPHERE Empties, no export data) and one warning
    explains why, with ``fallback_reason`` naming the cause.

    Either way the Empty is parented under the carrier Empty of its
    emitter's node (or the rig root) with the local position from the
    carrier rest matrix — the 0.9.0 carrier-matrix fix (see
    :func:`_build_light_objects`); the rotation is in the Empty's
    local space, which is what XP2B's bake matrix consumes.
    """
    objects = []
    if not parsed.emitters:
        return objects
    if not xp2b_path and fallback_reason and warnings is not None:
        warnings.append(fallback_reason)
    for emitter in parsed.emitters:
        carrier = carrier_anc[emitter.node] if emitter.node < len(carrier_anc) else None
        if carrier is not None and carrier in node_objects:
            parent = node_objects[carrier]
            # 0.9.0: carrier Empty's actual rest matrix (see
            # _build_light_objects); node_xform is the fallback only.
            if carrier_rest_matrices is not None and carrier in carrier_rest_matrices:
                parent_matrix = carrier_rest_matrices[carrier]
                parent_is_world = True
            else:
                parent_matrix = _matrix4_from_xform12(node_xform[carrier])
                parent_is_world = False
        else:
            parent = active_obj
            parent_matrix = (root_rest_matrix if root_rest_matrix is not None
                             else Matrix.Identity(4))
            parent_is_world = True
        location = parent_matrix.inverted() @ Vector(
            emitter.world_position_blender)
        if xp2b_path:
            obj = bpy.data.objects.new(
                f"{emitter.name or 'emitter'}_emitter", None)
            obj.empty_display_type = "PLAIN_AXES"
            obj.empty_display_size = 0.15
            obj.rotation_mode = "XYZ"
            collection.objects.link(obj)
            obj.parent = parent
            obj.location = location
            psi, the, phi = emitter.direction
            # XP2B writes phi=-eulerZ, theta=eulerX, psi=eulerY
            # (xplane_empty.py:87-98), so the importer sets the exact
            # inverse: euler = (the, phi, -psi).  0.14.0: compose the
            # attached-orientation correction (see
            # _attached_rotation_correction) so the Empty's world
            # rotation equals the file-stack reading.
            if parent_is_world:
                corr = _attached_rotation_correction(
                    parsed, emitter.node, parent_matrix, root_rest_matrix)
            else:
                corr = None
            if corr is not None:
                raw = Euler((math.radians(the), math.radians(phi),
                             math.radians(-psi)), "XYZ")
                obj.rotation_euler = (corr @ raw.to_matrix()).to_euler("XYZ")
            else:
                obj.rotation_euler = (
                    math.radians(the), math.radians(phi), math.radians(-psi))
            try:
                props = obj.xplane.special_empty_props
                props.special_type = "emitter_particle"
                props.emitter_props.name = emitter.name
                if emitter.index is not None:
                    props.emitter_props.index_enabled = True
                    props.emitter_props.index = emitter.index
            except Exception:
                pass
            try:
                obj["xplane_emitter_name"] = emitter.name
                obj["xplane_emitter_position"] = (
                    float(emitter.position[0]),
                    float(emitter.position[1]),
                    float(emitter.position[2]),
                )
                obj["xplane_emitter_angles"] = (
                    float(psi), float(the), float(phi))
                if parsed.particle_system:
                    obj["xplane_particle_system"] = parsed.particle_system
            except Exception:
                pass
            # 0.12.0 (B1): the emitter belongs to exactly one LOD bucket.
            if parsed.lods:
                _set_lod_vector(obj, (emitter.lod,))
            objects.append(obj)
            continue
        # Fallback: 0.9.0 reference markers (no export data).
        obj = bpy.data.objects.new(
            f"{emitter.name or 'emitter'}_emitter", None)
        obj.empty_display_type = "SPHERE"
        obj.empty_display_size = 0.15
        collection.objects.link(obj)
        obj.parent = parent
        obj.location = location
        try:
            obj["xplane_emitter_name"] = emitter.name
            obj["xplane_emitter_position"] = (
                float(emitter.position[0]),
                float(emitter.position[1]),
                float(emitter.position[2]),
            )
            if parsed.particle_system:
                obj["xplane_particle_system"] = parsed.particle_system
        except Exception:
            pass
        objects.append(obj)
    return objects


def _build_magnet_objects(parsed, node_objects, carrier_anc, node_xform,
                          active_obj, collection, magnet_warnings,
                          cockpit=None,
                          carrier_rest_matrices=None, root_rest_matrix=None):
    """Create Empties for the parsed MAGNET lines (0.10.0, DESIGN-0.10 §2.1).

    One Empty per MAGNET line, parented under the carrier Empty of its
    node's node (or the rig root) with the local position from the
    carrier rest matrix — exactly like lights/emitters (0.9.0), because
    real MAGNET lines sit at local (0,0,0) inside ANIM_begin placement
    blocks and their effective position is the carrier pivot.

    When the layer export type is cockpit and XPlane2Blender is
    available, the Empty is native (``special_type = "magnet"``) so the
    re-export writes the MAGNET line back.  Otherwise the line is
    carried verbatim as a custom attribute on the file-root object —
    XPlane2Blender writes object custom attributes from any object
    including the root (``xplane_object.py:101-118`` collectCustomAttributes),
    and the line is recomputed with the effective (rest-pose) world
    position, not the raw local numbers, so it stays correct outside
    its ANIM block.  When XPlane2Blender is not available at all there
    is no export path, so a reference marker Empty (like the 0.9.0
    emitter markers) preserves the magnet in the scene instead.
    """
    objects = []
    if not parsed.magnets:
        return objects
    effective_cockpit = parsed.is_cockpit if cockpit is None else bool(cockpit)
    xp2b = _xp2b_available()
    for magnet in parsed.magnets:
        carrier = carrier_anc[magnet.node] if magnet.node < len(carrier_anc) else None
        if carrier is not None and carrier in node_objects:
            parent = node_objects[carrier]
            if carrier_rest_matrices is not None and carrier in carrier_rest_matrices:
                parent_matrix = carrier_rest_matrices[carrier]
                parent_is_world = True
            else:
                parent_matrix = _matrix4_from_xform12(node_xform[carrier])
                parent_is_world = False
        else:
            parent = active_obj
            parent_matrix = (root_rest_matrix if root_rest_matrix is not None
                             else Matrix.Identity(4))
            parent_is_world = True
        location = parent_matrix.inverted() @ Vector(
            magnet.world_position_blender)
        if effective_cockpit and xp2b:
            obj = bpy.data.objects.new(
                f"{magnet.debug_name or 'magnet'}_magnet", None)
            obj.empty_display_type = "PLAIN_AXES"
            obj.empty_display_size = 0.15
            collection.objects.link(obj)
            obj.parent = parent
            obj.location = location
            phi, theta, psi = magnet.direction
            # XP2B writes phi=-eulerZ, theta=eulerX, psi=eulerY
            # (xplane_empty.py:107-130), so the importer sets the
            # exact inverse: euler = (theta, psi, -phi).  0.14.0:
            # compose the attached-orientation correction (see
            # _attached_rotation_correction).
            if parent_is_world:
                corr = _attached_rotation_correction(
                    parsed, magnet.node, parent_matrix, root_rest_matrix)
            else:
                corr = None
            if corr is not None:
                raw = Euler((math.radians(theta), math.radians(psi),
                             math.radians(-phi)), "XYZ")
                obj.rotation_euler = (corr @ raw.to_matrix()).to_euler("XYZ")
            else:
                obj.rotation_euler = (
                    math.radians(theta), math.radians(psi), math.radians(-phi))
            try:
                props = obj.xplane.special_empty_props
                props.special_type = "magnet"
                props.magnet_props.debug_name = magnet.debug_name
                types = {t.strip() for t in magnet.magnet_type.split("|")}
                props.magnet_props.magnet_type_is_xpad = "xpad" in types
                props.magnet_props.magnet_type_is_flashlight = (
                    "flashlight" in types)
            except Exception:
                magnet_warnings.append(
                    f"magnet '{magnet.debug_name}' on '{obj.name}': "
                    "could not set XPlane2Blender magnet properties")
            try:
                obj["xplane_magnet_name"] = magnet.debug_name
                obj["xplane_magnet_type"] = magnet.magnet_type
            except Exception:
                pass
            # 0.12.0 (B1): the magnet belongs to exactly one LOD bucket.
            if parsed.lods:
                _set_lod_vector(obj, (magnet.lod,))
            objects.append(obj)
            continue
        # Fallback: verbatim carry on the file-root object (DESIGN-0.10
        # §2.1).  The position is the effective rest-pose world position
        # in X-Plane coordinates, not the raw local numbers — and so is
        # the orientation: 0.14.2 composes the node-stack rotation into
        # the angles (see _magnet_verbatim_direction), because the line
        # is written outside any ANIM block and X-Plane reads it in the
        # file frame.  The raw angles alone lost the statics folded into
        # a keyed_rot carrier (~90 deg off).
        x, y, z = _blender_to_xp_vec(magnet.world_position_blender)
        phi, theta, psi = _magnet_verbatim_direction(parsed, magnet)
        value = (
            f"{magnet.debug_name} {magnet.magnet_type} "
            f"{x:.6g} {y:.6g} {z:.6g} {phi:.6g} {theta:.6g} {psi:.6g}")
        carried = False
        try:
            item = active_obj.xplane.customAttributes.add()
            item.name = "MAGNET"
            item.value = value
            carried = True
        except Exception:
            pass
        if carried:
            magnet_warnings.append(
                f"magnet '{magnet.debug_name}' carried verbatim "
                "(layer export type is not cockpit)")
        else:
            # No XPlane2Blender at all: a reference marker preserves
            # the magnet in the scene (mirrors the 0.9.0 emitter
            # markers); it carries no export data.
            obj = bpy.data.objects.new(
                f"{magnet.debug_name or 'magnet'}_magnet", None)
            obj.empty_display_type = "SPHERE"
            obj.empty_display_size = 0.15
            collection.objects.link(obj)
            obj.parent = parent
            obj.location = location
            try:
                obj["xplane_magnet_name"] = magnet.debug_name
                obj["xplane_magnet_type"] = magnet.magnet_type
            except Exception:
                pass
            objects.append(obj)
            magnet_warnings.append(
                f"magnet '{magnet.debug_name}' kept as a reference "
                "marker only (XPlane2Blender unavailable)")
    return objects


def _build_wheel_objects(parsed, node_objects, carrier_anc, node_xform,
                         active_obj, collection, warnings,
                         carrier_rest_matrices=None, root_rest_matrix=None):
    """Create wheel Empties for the parsed ATTR_landing_gear lines (B3).

    0.12.0 (DESIGN-0.12 §3.3): XPlane2Blender writes a wheel Empty back
    as ``ATTR_landing_gear`` (xplane_empty.py:127-144, version >= 1220)
    with phi=-eulerZ, theta=eulerX, psi=eulerY — the same convention as
    MAGNET — so the importer sets the exact inverse
    euler = (theta, psi, -phi).  ``special_type = "wheel"``,
    ``wheel_props.gear_index`` / ``wheel_index`` carry the two indices.

    The semantics of gear_index / wheel_index are UNKNOWN (6 unknowns
    in DESIGN-0.12 §3.3: which wheel is which, what the indices count,
    whether they must be contiguous, ...).  Nothing is invented here:
    the two integers are carried verbatim, and the matrix row stays
    Partial ("implemented, awaiting test file") until a real XP12 file
    proves the sim reads them.  A CIRCLE display type (not PLAIN_AXES /
    SPHERE) marks the Empty as a wheel in the viewport.

    0.14.0 (GEAR): the orientation semantics ARE resolved — the line's
    (phi, theta, psi) are read in the file-stack frame at the line
    (OBJ8 spec animation rule; the visual tyre's orientation in the
    sim includes the same statics, so the physics wheel must too).
    The Empty's local rotation therefore carries the
    attached-orientation correction (see
    :func:`_attached_rotation_correction`): without it a wheel under
    a keyed_rot carrier lost the statics folded into the bone's axis
    and re-exported ~90 deg off (A330/SF-50 nose gear).
    """
    objects = []
    if not parsed.landing_gears:
        return objects
    xp2b = _xp2b_available()
    for gear in parsed.landing_gears:
        carrier = carrier_anc[gear.node] if gear.node < len(carrier_anc) else None
        if carrier is not None and carrier in node_objects:
            parent = node_objects[carrier]
            if carrier_rest_matrices is not None and carrier in carrier_rest_matrices:
                parent_matrix = carrier_rest_matrices[carrier]
                parent_is_world = True
            else:
                parent_matrix = _matrix4_from_xform12(node_xform[carrier])
                parent_is_world = False
        else:
            parent = active_obj
            parent_matrix = (root_rest_matrix if root_rest_matrix is not None
                             else Matrix.Identity(4))
            parent_is_world = True
        location = parent_matrix.inverted() @ Vector(
            gear.world_position_blender)
        if xp2b:
            obj = bpy.data.objects.new(
                f"gear{gear.gear_index}_wheel{gear.wheel_index}", None)
            obj.empty_display_type = "CIRCLE"
            obj.empty_display_size = 0.15
            collection.objects.link(obj)
            obj.parent = parent
            obj.location = location
            phi, theta, psi = gear.direction
            # 0.14.0: compose the attached-orientation correction
            # (see _attached_rotation_correction) so the Empty's world
            # rotation equals the file-stack reading.
            if parent_is_world:
                corr = _attached_rotation_correction(
                    parsed, gear.node, parent_matrix, root_rest_matrix)
            else:
                corr = None
            if corr is not None:
                raw = Euler((math.radians(theta), math.radians(psi),
                             math.radians(-phi)), "XYZ")
                obj.rotation_euler = (corr @ raw.to_matrix()).to_euler("XYZ")
            else:
                obj.rotation_euler = (
                    math.radians(theta), math.radians(psi), math.radians(-phi))
            try:
                props = obj.xplane.special_empty_props
                props.special_type = "wheel"
                props.wheel_props.gear_index = int(gear.gear_index)
                props.wheel_props.wheel_index = int(gear.wheel_index)
            except Exception:
                warnings.append(
                    f"landing gear gear {gear.gear_index} wheel "
                    f"{gear.wheel_index}: could not set XPlane2Blender "
                    "wheel properties")
            try:
                obj["xplane_landing_gear"] = (
                    f"gear{gear.gear_index}/wheel{gear.wheel_index}")
                obj["xplane_landing_gear_position"] = (
                    float(gear.position[0]), float(gear.position[1]),
                    float(gear.position[2]))
                obj["xplane_landing_gear_angles"] = (
                    float(phi), float(theta), float(psi))
            except Exception:
                pass
            # 0.12.0 (B1): the wheel belongs to exactly one LOD bucket.
            if parsed.lods:
                _set_lod_vector(obj, (gear.lod,))
            objects.append(obj)
            continue
        # No XPlane2Blender: a reference marker preserves the gear in
        # the scene (mirrors the 0.9.0 emitter markers); it carries no
        # export data.
        obj = bpy.data.objects.new(
            f"gear{gear.gear_index}_wheel{gear.wheel_index}", None)
        obj.empty_display_type = "CIRCLE"
        obj.empty_display_size = 0.15
        collection.objects.link(obj)
        obj.parent = parent
        obj.location = location
        try:
            obj["xplane_landing_gear"] = (
                f"gear{gear.gear_index}/wheel{gear.wheel_index}")
        except Exception:
            pass
        objects.append(obj)
        warnings.append(
            f"landing gear gear {gear.gear_index} wheel "
            f"{gear.wheel_index} kept as a reference marker only "
            "(XPlane2Blender unavailable)")
    return objects


def _build_line_objects(parsed, node_objects, carrier_anc, node_xform,
                        active_obj, collection, materials, warnings,
                        carrier_rest_matrices=None, root_rest_matrix=None,
                        rig_mode=True):
    """Create edge-only line meshes for the parsed LINES commands (B2).

    0.12.0 (DESIGN-0.12 §2.5/§6): one mesh object per LineCommand, with
    edges only (no faces), a ``xplane_line_color`` POINT-domain color
    attribute (the per-vertex RGB from the VLINE table) and the marker
    ``obj["xplane_line_mesh"] = True``.  The bundled patch
    (``xplane_patch_xp2b``) reads that marker at export time and writes
    the VLINE rows + the LINES command; the object also gets
    ``override_weight = True`` and weight 9000 + the command's index in
    source order — XPlane2Blender's own Lines weight band
    (xplane_props.py:2162: "Meshes 0-8999, Lines 9000-9999, Lights
    >= 10000").

    The command's ``offset``/``count`` index the SHARED index table
    (the same table TRIS reads); the entries are indices into the
    VLINE table.  In rig mode the VLINE rows are raw local (like VT)
    and the command's node transform is applied, exactly like
    triangles; in static mode the rows are already matrix-stack-posed
    into the file frame.  The dominant material goes in slot 0 (the
    one the patch's material block uses), so the line's state is the
    command's material.  No material, texture or colour is attached to
    any other object here — the colour lives on the line mesh itself,
    as the spec requires.
    """
    objects = []
    if not parsed.line_commands:
        return objects
    for index, command in enumerate(parsed.line_commands):
        carrier = carrier_anc[command.node] if command.node < len(carrier_anc) else None
        if carrier is not None and carrier in node_objects:
            parent = node_objects[carrier]
            if carrier_rest_matrices is not None and carrier in carrier_rest_matrices:
                parent_matrix = carrier_rest_matrices[carrier]
            else:
                parent_matrix = _matrix4_from_xform12(node_xform[carrier])
        else:
            parent = active_obj
            parent_matrix = (root_rest_matrix if root_rest_matrix is not None
                             else Matrix.Identity(4))
        # The command's VLINE rows, via the shared index table (the
        # same table TRIS reads); the entries are indices into the
        # VLINE table.  In rig mode the rows are raw local (like VT)
        # and the command's node transform is applied, exactly like
        # triangles; in static mode the rows are already
        # matrix-stack-posed into the file frame.
        rows = []
        for entry in command.vertex_indices:
            if 0 <= int(entry) < len(parsed.line_vertices):
                rows.append(parsed.line_vertices[int(entry)])
        if len(rows) < 2:
            warnings.append(
                f"LINES command {index} has {len(rows)} vertex/vertices; skipped")
            continue
        if rig_mode and 0 <= command.node < len(node_xform):
            xform = _matrix4_from_xform12(node_xform[command.node])
            verts = [xform @ Vector(row[:3]) for row in rows]
        else:
            verts = [Vector(row[:3]) for row in rows]
        mesh = bpy.data.meshes.new(f"lines_{index}")
        mesh.from_pydata([tuple(v) for v in verts], [(i, i + 1) for i in range(0, len(verts) - 1, 2)], [])
        mesh.update()
        try:
            attr = mesh.color_attributes.new(
                name="xplane_line_color", type="FLOAT_COLOR", domain="POINT")
            colors = []
            for row in rows:
                rgb = row[3:6] if len(row) >= 6 else (1.0, 1.0, 1.0)
                colors.extend((float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0))
            attr.data.foreach_set("color", colors)
        except Exception as exc:  # noqa: BLE001 - colour is best-effort
            warnings.append(
                f"LINES command {index}: could not set the line colour "
                f"attribute ({exc})")
        # The dominant material in slot 0 (the patch's material block
        # uses it); the LOD vector marks the bucket.
        if 0 <= command.mat_index < len(materials):
            mesh.materials.append(materials[command.mat_index])
        obj = bpy.data.objects.new(f"lines_{index}", mesh)
        collection.objects.link(obj)
        obj.parent = parent
        try:
            obj["xplane_line_mesh"] = True
            obj["xplane_line_command"] = int(index)
            obj["xplane_line_vertex_count"] = int(len(verts))
            if 0 <= command.mat_index < len(materials):
                obj["xplane_line_material"] = materials[command.mat_index].name
        except Exception:
            pass
        # Weight band 9000+ (XP2B's Lines band); the patch reads the
        # marker, not the weight, but the weight keeps the exporter
        # ordering honest if XP2B ever reads it.
        try:
            if hasattr(obj, "xplane"):
                obj.xplane.override_weight = True
                obj.xplane.weight = 9000 + index
        except Exception:
            pass
        # 0.12.0 (B1): the line mesh belongs to exactly one LOD bucket.
        if parsed.lods:
            _set_lod_vector(obj, (command.lod,))
        # 0.12.0 (C1): hud_glass lives on the mesh object.
        try:
            if (0 <= command.mat_index < len(parsed.material_specs)
                    and getattr(parsed.material_specs[command.mat_index],
                                "hud_glass", False)
                    and hasattr(obj, "xplane")):
                obj.xplane.hud_glass = True
        except Exception:
            pass
        objects.append(obj)
    return objects


# ---------------------------------------------------------------------------
# 0.9.0 rig post-processing: rebase, collapse (DESIGN-0.9)
#
# DESIGN-0.9 §2.2 (move the file-root Empty to the mesh centroid) was
# REVERTED before delivery: the root Empty MUST stay at the OBJ datum
# (0,0,0).  Moving it without compensating the children displaces every
# file's content in the Blender scene by its own centroid (SF-50 gear:
# the nose-gear tire mesh moved 2.8 m; in .acf mode each file shifted
# by its own centroid and the aircraft came apart in the viewport), and
# compensating the children instead would shift the EXPORT by the
# centroid — the exporter bakes mesh vertices and bone transforms
# relative to the root (the anchor bone), so the root offset cancels
# in the export but not in the scene.  Within this rig architecture
# the root at the datum is the only place where the scene and the
# export agree: the root is the file anchor, not a grab handle.
# The rebase (§2.1) stays: it compensates children, so meshes stay at
# datum positions.  No centroid code remains in this file.
# ---------------------------------------------------------------------------

def _fcurve_location_keys(obj):
    """Location F-curves of an object (empty list when it has none)."""
    if not obj.animation_data or not obj.animation_data.action:
        return []
    return [fc for fc in obj.animation_data.action.fcurves
            if fc.data_path == "location"]


def _has_transform_keys(obj):
    """True when the object has any location/rotation/scale F-curves."""
    if not obj.animation_data or not obj.animation_data.action:
        return False
    return any(fc.data_path in ("location", "rotation_axis_angle",
                                "rotation_euler", "rotation_quaternion",
                                "scale")
               for fc in obj.animation_data.action.fcurves)


def _descendants(obj):
    """All descendant objects of ``obj`` (depth-first)."""
    out = []
    for child in obj.children:
        out.append(child)
        out.extend(_descendants(child))
    return out


# 0.11.0: _world_bbox_centre was inlined into
# _rebase_translation_controls as _cached_bbox_centre (one
# cached bbox per mesh, unioned per control — SPEED-AUDIT H3).


def _rebase_translation_controls(node_objects, root_obj):
    """Rebase translation-only controls onto their meshes (DESIGN-0.9 §2.1).

    For every ``keyed_trans`` Empty with location F-curves and no
    rotation keys, when its rest world position is further than 0.25 m
    — or than 50% of the controlled bbox diagonal, which catches small
    parts like the C172 throttle lever (0.4 m off a 0.06 m part) — from
    the centre of the meshes it controls (direct mesh children first,
    else all descendant meshes), move the Empty onto that centre and
    compensate every direct child so its world transform is unchanged
    at every frame.  The compensation is exact matrix maths, not a
    hand-subtracted offset:

    * the Empty's own location keys shift by one uniform local delta
      (keyframe values are absolute local locations; a uniform shift
      preserves the relative motion exactly) and its dataref curve is
      untouched;
    * each direct child — mesh, light, emitter or Empty — gets its
      local location shifted by ``-R_E^-1 @ delta`` (``R_E`` the
      Empty's local rotation), which cancels the parent's shift at
      every frame because the parent's rotation is constant (a
      translation control has no rotation keys) and both shifts share
      the parent's frame.  Rotation children keep their pivots
      exactly; their world positions do not move.

    Never rebased: rotation-keyed Empties (Laminar uses distant
    virtual hinges — moving one would change the motion and break the
    roundtrip), visibility carriers, file roots and emitter markers.
    A control with no mesh at all is left alone: it is a real
    animation channel even when it moves nothing visible.

    Runs at rest pose (frame 0) on a single world-matrix snapshot: each
    rebase preserves every descendant's world matrix, so later rebases
    see the same world positions and the order does not matter.
    Returns the list of rebased Empty names.
    """
    scene = bpy.context.scene
    scene.frame_set(0)
    bpy.context.view_layer.update()
    # 0.11.0 (SPEED-AUDIT H3): one traversal builds the children map and
    # the world-matrix snapshot; each mesh's world bbox is computed once
    # and cached, then unioned per control.  Same matrices, same deltas,
    # same key shifts as before — the old code re-walked the whole
    # subtree through obj.children (an RNA property whose access runs a
    # Python genexpr per call) for every control, snapshotted
    # matrix_world recursively per object, and re-transformed 8 corners
    # per mesh for every ancestor control above it.
    children_map = {}
    all_objects = []
    seen = set()
    stack = [root_obj] + list(node_objects.values())
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        all_objects.append(obj)
        kids = list(obj.children)
        children_map[id(obj)] = kids
        stack.extend(kids)
    world = {id(obj): obj.matrix_world.copy() for obj in all_objects}

    def _descendants_mapped(obj):
        out = []
        pending = list(children_map.get(id(obj), ()))
        while pending:
            child = pending.pop()
            out.append(child)
            pending.extend(children_map.get(id(child), ()))
        return out

    # One world bbox per mesh (min/max over its 8 transformed corners —
    # exactly the points the old per-control _world_bbox_centre used).
    mesh_bbox = {}
    for obj in all_objects:
        if obj.type != "MESH":
            continue
        mw = world.get(id(obj))
        if mw is None:
            continue
        corners = [mw @ Vector(corner) for corner in obj.bound_box]
        xs = [p.x for p in corners]
        ys = [p.y for p in corners]
        zs = [p.z for p in corners]
        mesh_bbox[id(obj)] = (
            Vector((min(xs), min(ys), min(zs))),
            Vector((max(xs), max(ys), max(zs))),
        )

    def _cached_bbox_centre(objects):
        los = [mesh_bbox[id(obj)][0] for obj in objects if id(obj) in mesh_bbox]
        his = [mesh_bbox[id(obj)][1] for obj in objects if id(obj) in mesh_bbox]
        if not los:
            return None, 0.0
        lo = Vector((min(p.x for p in los), min(p.y for p in los),
                     min(p.z for p in los)))
        hi = Vector((max(p.x for p in his), max(p.y for p in his),
                     max(p.z for p in his)))
        return (lo + hi) / 2, (hi - lo).length

    rebased = []
    for empty in list(node_objects.values()):
        if empty.get("xplane_node_kind") != "keyed_trans":
            continue
        loc_curves = _fcurve_location_keys(empty)
        if not loc_curves:
            continue
        if empty.animation_data and empty.animation_data.action:
            if any(fc.data_path.startswith("rotation")
                   for fc in empty.animation_data.action.fcurves):
                continue  # never rebase a rotation-keyed Empty
        direct = [c for c in empty.children if c.type == "MESH"]
        controlled = direct if direct else [
            o for o in _descendants_mapped(empty) if o.type == "MESH"]
        centre, diagonal = _cached_bbox_centre(controlled)
        if centre is None:
            continue  # controls no mesh: a real channel, leave alone
        pos = world[id(empty)].translation
        delta = centre - pos
        if delta.length <= 0.25 and delta.length <= 0.5 * diagonal:
            continue
        # The Empty's local shift (in its parent's space).
        parent_world = (world[id(empty.parent)]
                        if empty.parent is not None and id(empty.parent) in world
                        else Matrix.Identity(4))
        parent_rot = parent_world.to_3x3()
        delta_local = parent_rot.inverted() @ delta
        for fc in loc_curves:
            for kp in fc.keyframe_points:
                kp.co[1] += delta_local[fc.array_index]
        empty.location = Vector(empty.location) + delta_local
        # Compensation for every direct child (see the docstring).
        local_rot = (parent_world.inverted() @ world[id(empty)]).to_3x3()
        delta_child = -(local_rot.inverted() @ delta_local)
        for child in list(empty.children):
            for fc in _fcurve_location_keys(child):
                for kp in fc.keyframe_points:
                    kp.co[1] += delta_child[fc.array_index]
            child.location = Vector(child.location) + delta_child
        rebased.append(empty.name)
    if rebased:
        bpy.context.view_layer.update()
    return rebased


def _collapse_static_wrappers(node_objects, root_obj):
    """Collapse static wrapper Empties (DESIGN-0.9 §2.3, narrow).

    Only Empties that carry NO animation keys, NO dataref and NO
    manipulator/light/visibility function, with exactly one child Empty
    and no mesh or light anywhere in their subtree, are collapsed: the
    child is reparented to the wrapper's parent (world transform
    preserved) and the wrapper is deleted.  File roots, visibility
    carriers and emitter markers are never collapsed.  In particular
    the 118 mesh-less ``keyed_trans`` Empties on the B738 are NOT
    collapsed: they carry location keys and a dataref, i.e. they are
    real animation channels, and deleting them would change channel
    counts and break the roundtrip contract.
    Returns the list of collapsed Empty names.  On every real aircraft
    in 0.8.1 this is empty: every non-root Empty carries keys or a
    dataref, so the collapse is hygiene that finds nothing to do —
    which is the correct, compatibility-first outcome.
    """
    collapsed = []
    changed = True
    while changed:
        changed = False
        for index, empty in list(node_objects.items()):
            if empty is root_obj:
                continue
            if empty.get("xplane_node_kind") == "visibility":
                continue
            if empty.get("xplane_dataref"):
                continue
            if _has_transform_keys(empty):
                continue
            if len(empty.children) != 1:
                continue
            child = empty.children[0]
            if child.type != "EMPTY":
                continue
            if _has_transform_keys(child):
                continue
            subtree = [child] + _descendants(child)
            if any(o.type in ("MESH", "LIGHT") for o in subtree):
                continue
            if any(o.get("xplane_emitter_name") for o in subtree):
                continue
            if any(o.get("xplane_magnet_name") for o in subtree):
                continue
            bpy.context.view_layer.update()
            child_world = child.matrix_world.copy()
            parent = empty.parent
            child.parent = parent
            if parent is not None:
                child.matrix_basis = parent.matrix_world.inverted() @ child_world
            else:
                child.matrix_basis = child_world
            del node_objects[index]
            name = empty.name
            bpy.data.objects.remove(empty, do_unlink=True)
            collapsed.append(name)
            changed = True
            break
    return collapsed


def _build_animated_objects(
    context,
    parsed: ParsedObj,
    base_name: str,
    filepath: str,
    materials: List[bpy.types.Material],
    *,
    include_hidden: bool,
    export_compatibility: bool,
    cockpit: Optional[bool] = None,
):
    """Create the compact animation rig.

    Only real animated (keyed) nodes become Empties, plus a root Empty when
    the file has no root-level geometry.  Static placement transforms, pivot
    translations and inverse bookkeeping translations are folded into the
    Empties' base transforms and into the mesh vertices, so the scene is
    reproduced exactly while the outliner stays small:

    * rotation node: Empty = ``T(t) @ R(Rs @ axis, angle)``; the static
      rotation ``Rs`` found before the node is folded into its children
      (``fold``), so their world matrix stays ``Empty_world @ Rs``;
    * translation node: Empty = ``T(t + Rs @ v(angle)) @ Rs`` (fixed
      rotation), no fold for children;
    * mesh: one mesh per rig parent (nearest animated Empty, or the root),
      with vertices already in that parent's local frame.

    * ``xp2b``: each Empty gets an XPlane2Blender dataref whose F-curve sits
      on the same whole preview frames as the transform curves.
    """
    collection = getattr(context, "collection", None) or context.scene.collection
    nodes = parsed.anim_nodes
    total_nodes = len(nodes)
    domains, frame_tables, preview_last = _preview_frame_table(nodes)
    labels = _animated_node_labels(nodes)
    control_empty_size, root_empty_size = _rig_empty_sizes(parsed)
    xp2b = bool(export_compatibility) and _xp2b_available()
    identity = Matrix.Identity(4)

    # ---- DFS fold: nearest carrier ancestor, static accumulator, fold ----
    # A "carrier" is a keyed node or a visibility node: the nearest ancestor
    # that becomes an Empty and owns a mesh bucket.  Visibility nodes are
    # treated exactly like keyed_trans nodes in the fold (identity fold, no
    # animation) — the only difference is that their Empty carries show/hide
    # datarefs and no Action.
    carrier_anc: List[Optional[int]] = [None] * total_nodes
    acc_static: List[Tuple[float, ...]] = [IDENTITY] * total_nodes
    fold: List[Matrix] = [identity] * total_nodes
    rig_info: Dict[int, dict] = {}

    for index in range(1, total_nodes):
        node = nodes[index]
        parent = node.parent if node.parent is not None else 0
        if node.kind == "static":
            carrier_anc[index] = carrier_anc[parent]
            acc_static[index] = (
                mat_mul(acc_static[parent], node.static_matrix)
                if node.static_matrix is not None else acc_static[parent]
            )
            fold[index] = fold[parent]
            continue
        if node.kind not in ("keyed_rot", "keyed_trans", "visibility"):
            carrier_anc[index] = carrier_anc[parent]
            acc_static[index] = acc_static[parent]
            fold[index] = fold[parent]
            continue

        parent_key = carrier_anc[parent]
        # Static transform between the nearest carrier ancestor's
        # post-animation frame and this node, in Blender axes.
        effective = fold[parent] @ _matrix_from_rows(mat_to_blender(acc_static[parent]))
        translation = effective.to_translation()
        rotation = effective.to_quaternion().to_matrix()
        info = {"parent_key": parent_key, "t": translation, "R": rotation}
        if node.kind == "keyed_rot":
            # R(axis, angle) about a fixed axis expressed in the parent's
            # post-animation frame; the static rotation is folded into children.
            axis = rotation @ Vector(_rotation_axis_blender(node.axis))
            if axis.length <= 1e-12:
                axis = Vector((0.0, 0.0, 1.0))
            axis.normalize()
            info["axis"] = (axis.x, axis.y, axis.z)
            fold[index] = rotation.to_4x4()
        elif node.kind == "visibility":
            # No animation: the Empty carries the whole effective transform
            # (location + rotation, set in the Empty loop below), and — like
            # a keyed_trans — it folds nothing into its children.
            fold[index] = identity
        else:
            # T(t + R @ v) @ R: the whole static part fits in the Empty.
            fold[index] = identity
        carrier_anc[index] = index
        acc_static[index] = IDENTITY
        rig_info[index] = info

    # ---- animated Empties, Actions and (optionally) XPlane2Blender datarefs
    node_objects: Dict[int, bpy.types.Object] = {}
    animated_nodes = 0
    visibility_nodes = 0
    action_count = 0
    export_datarefs = 0
    export_visibility_datarefs = 0

    for index in sorted(rig_info):
        node = nodes[index]
        info = rig_info[index]
        is_visibility = node.kind == "visibility"
        if is_visibility:
            visibility_nodes += 1
        else:
            animated_nodes += 1
        empty = bpy.data.objects.new(f"{base_name}_{labels[index]}", None)
        empty.empty_display_type = "PLAIN_AXES"
        empty.empty_display_size = control_empty_size
        collection.objects.link(empty)
        parent_key = info["parent_key"]
        if parent_key is not None and parent_key in node_objects:
            empty.parent = node_objects[parent_key]
        node_objects[index] = empty

        empty["xplane_node_index"] = int(index)
        empty["xplane_node_kind"] = node.kind
        empty["xplane_parent_key"] = int(parent_key) if parent_key is not None else -1
        empty["xplane_dataref"] = node.dataref
        empty["xplane_animated"] = not is_visibility
        empty["xplane_rest_dataref_value"] = float(node.rest_dataref_value)
        # 0.12.0 (B1): each node belongs to exactly one LOD bucket; the
        # Empty's vector carries it (the root Empty keeps the default —
        # override_lods False — so it is written in every bucket).
        if parsed.lods:
            _set_lod_vector(empty, (node.lod,))
        if is_visibility:
            # Visibility rules are the Empty's whole content: no transform
            # keys, no Action.  Stored as JSON for inspection and for the
            # roundtrip test; the exporter reads the dataref entries below.
            empty["xplane_keys"] = json.dumps(
                [[r.kind, r.v1, r.v2, r.dataref, r.loop] for r in node.visibility],
                separators=(",", ":"),
            )
            empty.location = info["t"]
            empty.rotation_mode = "QUATERNION"
            empty.rotation_quaternion = info["R"].to_quaternion()
            if xp2b and hasattr(empty, "xplane") and hasattr(empty.xplane, "datarefs"):
                for rule in node.visibility:
                    # Show/hide datarefs must NOT get a value F-curve: the
                    # exporter writes them from the entry alone, and a curve
                    # would make it treat the rule as a transform.
                    dataref_index = len(empty.xplane.datarefs)
                    dataref = empty.xplane.datarefs.add()
                    dataref.path = rule.dataref
                    try:
                        dataref.anim_type = rule.kind
                        dataref.show_hide_v1 = float(rule.v1)
                        dataref.show_hide_v2 = float(rule.v2)
                        if rule.loop:
                            dataref.loop = float(rule.loop)
                    except Exception:
                        pass
                    export_visibility_datarefs += 1
            continue

        # 0.10.0: the full key list, duplicates included (detent steps).
        # Sorted stably by dataref value, so file order among equal values
        # — the step order — is preserved.
        own_keys = sorted(node.keys, key=lambda item: item[0])
        empty["xplane_keys"] = json.dumps(
            [[dr, list(vals)] for dr, vals in own_keys], separators=(",", ":")
        )
        # 0.7.0: ANIM_keyframe_loop for this node's key table (also written
        # to the XPlane2Blender dataref below when export compatibility is on).
        empty["xplane_loop"] = float(node.loop)
        domain = domains.get(node.dataref)
        base_frames = frame_tables.get(node.dataref, {})
        # 0.10.0: one preview frame per key, not per distinct value.
        own_key_frames = _own_key_frames(node.keys, base_frames)
        preview_last = max(
            preview_last,
            max([frame for frame, _, _ in own_key_frames], default=preview_last),
        )

        dataref_channel = None
        if xp2b and hasattr(empty, "xplane") and hasattr(empty.xplane, "datarefs"):
            # The new dataref is appended at the end of the collection;
            # use its real index instead of assuming datarefs[0].
            dataref_index = len(empty.xplane.datarefs)
            dataref = empty.xplane.datarefs.add()
            dataref.path = node.dataref
            try:
                dataref.anim_type = "transform"
                dataref.value = float(node.rest_dataref_value)
                # 0.7.0: ANIM_keyframe_loop for this node's key table.
                if node.loop:
                    dataref.loop = float(node.loop)
            except Exception:
                pass
            export_datarefs += 1
            # XPlane2Blender reads keyframe.co[1] as the dataref value and
            # int(keyframe.co[0]) as the timeline frame at which the object's
            # transform is sampled, so both curves share the whole-frame table.
            # 0.10.0: one point per key — a detent step is two points with
            # the same value at adjacent frames.
            dataref_channel = (
                f"xplane.datarefs[{dataref_index}].value", 0,
                [(frame, float(value)) for frame, value, _ in own_key_frames],
            )

        if node.kind == "keyed_rot":
            axis = info["axis"]
            rest_output = (math.radians(float(node.rest_scalar)),)

            def rot_output(values):
                return (math.radians(float(values[0])),)

            points, edge_frames = _preview_points(
                own_key_frames, domain, base_frames, rest_output, rot_output)
            preview_last = max(preview_last, max(edge_frames, default=preview_last))
            empty["xplane_preview_edge_frames"] = json.dumps(
                edge_frames, separators=(",", ":"))
            empty.location = info["t"]
            empty.rotation_mode = "AXIS_ANGLE"
            empty.rotation_axis_angle = (rest_output[0], axis[0], axis[1], axis[2])
            channels = [("rotation_axis_angle", 0, [(f, v[0]) for f, v in points])]
            if dataref_channel is not None:
                channels.append(dataref_channel)
            _create_action(empty, f"{empty.name}_Action", channels)
        else:
            rotation = info["R"]
            empty.rotation_mode = "QUATERNION"
            empty.rotation_quaternion = rotation.to_quaternion()

            def translate(values):
                return info["t"] + rotation @ Vector(
                    xp_to_blender_vec(float(values[0]), float(values[1]), float(values[2]))
                )

            rest_loc = translate(node.rest_translation)
            points, edge_frames = _preview_points(
                own_key_frames, domain, base_frames, rest_loc, translate)
            preview_last = max(preview_last, max(edge_frames, default=preview_last))
            empty["xplane_preview_edge_frames"] = json.dumps(
                edge_frames, separators=(",", ":"))
            empty.location = rest_loc
            channels = []
            for axis_index in range(3):
                channels.append((
                    "location", axis_index,
                    [(f, v[axis_index]) for f, v in points],
                ))
            if dataref_channel is not None:
                channels.append(dataref_channel)
            _create_action(empty, f"{empty.name}_Action", channels)
        action_count += 1

    rig_warnings = _validate_rig_empties(node_objects, xp2b=xp2b)
    for warning in rig_warnings:
        print(f"X-Plane OBJ import: rig warning: {warning}")

    # ---- geometry: one mesh per rig parent --------------------------------
    # 0.7.0: buckets split by (carrier, manipulator, light level).  A
    # manipulator and a light level both live on the mesh object, so each
    # distinct combination is its own mesh object.
    # 0.10.0: buckets also split by draw state — a mesh object is never a
    # mix of drawn and no-draw (ATTR_draw_disable) triangles, so the
    # dominant material in slot 0 (the one XPlane2Blender reads) always
    # carries the right draw flag for the whole object.
    # 0.14.2: the _spec name suffix is added only when the file has two
    # or more distinct effective specular levels (same rule as the
    # static path) — a single-level file keeps its exact 0.14.1 mesh
    # names.
    _rig_spec_levels = {round(float(s.shiny), 4)
                        if getattr(s, "shiny_set", False)
                        else round(float(s.specular), 4)
                        for s in parsed.material_specs}
    _rig_multi_spec_levels = len(_rig_spec_levels) > 1
    node_xform = [
        _xform12(fold[i] @ _matrix_from_rows(mat_to_blender(acc_static[i])))
        for i in range(total_nodes)
    ]
    buckets: Dict[Tuple, Tuple[List[int], list]] = {}
    for tri_index, node_index in enumerate(parsed.anim_tri_nodes):
        node_index = int(node_index)
        parent_key = carrier_anc[node_index]
        manip_index = int(parsed.manip_tri[tri_index]) if tri_index < len(parsed.manip_tri) else -1
        light_index = int(parsed.light_level_tri[tri_index]) if tri_index < len(parsed.light_level_tri) else -1
        # 0.10.0: draw state of this triangle's material (see above).
        draw_disabled = False
        hard_key = (None, False)
        poly_os = 0
        shadow_local = True
        draped = False
        solid_camera = False
        cockpit_region = None
        # 0.12.0 (B1/C1/C5/C3): the LOD bucket and the per-material
        # state that joins the bucket key — a mixed bucket would export
        # the dominant material's flag for the rest (the 0.11.0 A2
        # pattern, extended to hud_glass / device / luminance / lod).
        # 0.14.2: the effective specular level joins the key too, for
        # the same reason (XP2B reads one material per mesh): batches
        # at different levels in one bucket would all export the
        # dominant level (c172/cockpit_panel_G1000.obj, 1.0 + 0.2).
        lod_index = (int(parsed.lod_tri[tri_index])
                     if tri_index < len(parsed.lod_tri) else 0)
        hud_glass = False
        device_key = None
        cockpit_luminance = None
        spec_level = 0.0
        if tri_index < len(parsed.face_materials):
            spec = parsed.material_specs[int(parsed.face_materials[tri_index])]
            draw_disabled = bool(spec.draw_disabled)
            # 0.11.0 (DESIGN-0.11 §0.1): every per-material XP2B prop
            # that the file can vary per batch joins the bucket key, so
            # a mixed bucket never exports the dominant material's flag
            # for the rest (A2/A3/A4/A5/A9).  No bucket explosion in
            # practice: these states have ~0 occurrences in real files.
            hard_key = (spec.hard_surface, bool(spec.hard_deck))
            poly_os = int(spec.poly_os)
            shadow_local = bool(spec.shadow_local)
            draped = bool(spec.draped)
            solid_camera = bool(spec.solid_camera)
            # 0.11.0 (A8/T9): the per-batch cockpit region joins the key
            # too — XP2B writes one material per mesh object, so batches
            # with different regions in one bucket would lose all but
            # the dominant material's region on re-export.  No real file
            # in the 191-file set has a numbered region, so this cannot
            # change any validation mesh count.
            cockpit_region = spec.cockpit_region
            hud_glass = bool(getattr(spec, "hud_glass", False))
            device_key = getattr(spec, "cockpit_device", None)
            cockpit_luminance = getattr(spec, "cockpit_luminance", None)
            spec_level = (round(float(spec.shiny), 4)
                          if getattr(spec, "shiny_set", False)
                          else round(float(spec.specular), 4))
        key = (parent_key, manip_index, light_index, draw_disabled,
               hard_key, poly_os, shadow_local, draped, solid_camera,
               cockpit_region, hud_glass, device_key, cockpit_luminance,
               lod_index, spec_level)
        entry = buckets.get(key)
        if entry is None:
            entry = ([], [])
            buckets[key] = entry
        entry[0].append(tri_index)
        entry[1].append(node_xform[node_index])

    def make_mesh_object(mesh_name, tri_indices, tri_transforms):
        vertices, loop_vertices, uvs, normals, face_mats, skipped = _build_blender_mesh_data(
            parsed, tri_indices, tri_transforms
        )
        ntri = len(face_mats)
        if ntri <= 0:
            return None, skipped
        order, face_mats = _dominant_material_order(face_mats, len(materials)) if xp2b \
            else (list(range(len(materials))), face_mats)
        nloops = ntri * 3
        mesh = bpy.data.meshes.new(mesh_name)
        mesh.vertices.add(len(vertices) // 3)
        mesh.vertices.foreach_set("co", vertices)
        mesh.loops.add(nloops)
        mesh.loops.foreach_set("vertex_index", loop_vertices)
        mesh.polygons.add(ntri)
        mesh.polygons.foreach_set("loop_start", array("i", range(0, nloops, 3)))
        mesh.polygons.foreach_set("loop_total", array("i", [3]) * ntri)
        mesh.polygons.foreach_set("material_index", face_mats)
        # 0.11.0 (DESIGN-0.11 A11): use_smooth per face from the batch's
        # shade state (default smooth).  face_mats are material-slot
        # indices after the dominant reorder, so the spec is
        # parsed.material_specs[order[slot]].  The literal ATTR_shade_*
        # lines never come back (XP2B has no shade writer); the effect
        # is preserved because XP2B uses geometric face normals for
        # non-smooth faces (xplane_mesh.py:129-133).
        smooth = array(
            "b",
            [0 if parsed.material_specs[
                order[int(m)] if int(m) < len(order) else 0].shade == "flat"
             else 1 for m in face_mats],
        ) if xp2b else array(
            "b",
            [0 if parsed.material_specs[int(m)].shade == "flat" else 1
             for m in face_mats],
        )
        mesh.polygons.foreach_set("use_smooth", smooth)
        # 0.11.0 (SPEED-AUDIT H1): no calc_edges — the H1 experiment
        # on the 429k-tri seats mesh proved update() without
        # calc_edges byte-identical (same digest incl. loop normals
        # (3.40 s vs 4.00 s).  Collapsing to a single update() was
        # also identical, but the second update stays: it is the
        # safety net after normals_split_custom_set (see below).
        mesh.update()
        uv_layer = mesh.uv_layers.new(name="UVMap")
        uv_layer.data.foreach_set("uv", uvs)
        # 0.8.1: pass the split normals as a float64 (N, 3) array instead
        # of building a 1.3M-tuple list of Python floats.  A float32 array
        # segfaults Blender 4.1.1, and normals_split_custom_set must be
        # called after mesh.update() (without it Blender crashes) — so
        # the two-update structure stays.  Verified identical loop
        # normals to the tuple path.
        # compat: on 3.6/4.0 the call is ignored unless use_auto_smooth
        # is on (compat.set_custom_normals enables it); on 4.1+ the
        # property is gone and the helper is a plain call.
        if _np is not None:
            compat.set_custom_normals(
                mesh,
                _np.frombuffer(normals, dtype=_np.float32)
                .astype(_np.float64).reshape(-1, 3))
        else:
            normal_tuples = [
                (normals[i], normals[i + 1], normals[i + 2])
                for i in range(0, nloops * 3, 3)
            ]
            compat.set_custom_normals(mesh, normal_tuples)
        mesh.update()
        for mat_index in order:
            mesh.materials.append(materials[mat_index])
        obj = bpy.data.objects.new(mesh_name, mesh)
        collection.objects.link(obj)
        obj["xplane_source"] = filepath
        obj["xplane_obj_version"] = int(parsed.version)
        obj["xplane_triangle_count"] = int(ntri)
        obj["xplane_lods"] = ", ".join(f"{l.near:g}-{l.far:g}" for l in parsed.lods)
        obj["xplane_pose"] = "anim-native"
        obj["xplane_keyframe_blocks"] = int(parsed.keyframe_blocks)
        obj["xplane_evaluated_keyframe_blocks"] = int(parsed.evaluated_keyframe_blocks)
        obj["xplane_ground_keyframe_blocks"] = int(parsed.ground_keyframe_blocks)
        obj["xplane_hidden_included"] = bool(include_hidden)
        return obj, skipped

    mesh_objects: List[bpy.types.Object] = []
    skipped_after_weld = 0
    root_mesh: Optional[bpy.types.Object] = None
    manip_warnings: List[str] = []
    manip_applied: Dict[str, int] = {}
    # 0.10.0: distinct manipulator records applied (a record can span
    # several buckets — e.g. drawn + no-draw parts — so the per-type
    # mesh count above is not the applied-record count).
    manip_applied_indices: set = set()
    # Root-level buckets first (plain geometry before manipulator / light
    # level variants, so the plain root mesh becomes the rig root), then by
    # carrier, manipulator, light level and draw state (drawn first),
    # then by the 0.11.0 bucket fields (§0.1: hard surface/deck,
    # poly_os, shadow on first, draped, solid_camera, cockpit region —
    # region None sorts first so the plain batch stays the root mesh).
    ordered_keys = sorted(
        buckets,
        key=lambda k: (k[0] is not None, k[0] if k[0] is not None else -1,
                       k[1], k[2], k[3], k[4][0] or "", k[4][1], k[5],
                       not k[6], k[7], k[8],
                       k[9] is not None, k[9] if k[9] is not None else -1,
                       k[10],
                       k[11] is not None, k[11][0] if k[11] is not None else "",
                       k[12] is not None, k[12] if k[12] is not None else -1,
                       k[13], k[14]),
    )
    for (parent_key, manip_index, light_index, draw_disabled,
         hard_key, poly_os, shadow_local, draped, solid_camera,
         cockpit_region, hud_glass, device_key, cockpit_luminance,
         lod_index, spec_level) in ordered_keys:
        tri_indices, tri_transforms = buckets[(
            parent_key, manip_index, light_index, draw_disabled,
            hard_key, poly_os, shadow_local, draped, solid_camera,
            cockpit_region, hud_glass, device_key, cockpit_luminance,
            lod_index, spec_level)]
        if parent_key is None:
            mesh_name = base_name
        else:
            mesh_name = f"{base_name}_{labels[parent_key]}_mesh"
        if manip_index >= 0:
            mesh_name += f"_manip{manip_index}"
        if light_index >= 0:
            mesh_name += f"_ll{light_index}"
        if draw_disabled:
            mesh_name += "_nodraw"
        # 0.11.0 (§0.1): suffixes only when non-default, so existing
        # mesh names stay stable.
        if hard_key[0]:
            mesh_name += f"_hard{hard_key[0]}"
            if hard_key[1]:
                mesh_name += "_deck"
        if poly_os:
            mesh_name += f"_os{poly_os}"
        if not shadow_local:
            mesh_name += "_noshadow"
        if draped:
            mesh_name += "_draped"
        if solid_camera:
            mesh_name += "_solidcam"
        if cockpit_region is not None:
            mesh_name += f"_region{cockpit_region}"
        # 0.12.0 (§0.1): suffixes only when non-default, so existing
        # mesh names stay stable.
        if hud_glass:
            mesh_name += "_hud"
        if device_key is not None:
            mesh_name += f"_dev{_device_suffix(device_key[0])}"
        # 0.14.2: suffix only when the file splits on specular at all,
        # so single-level mesh names stay exactly as in 0.14.1.
        if spec_level and _rig_multi_spec_levels:
            mesh_name += f"_spec{spec_level:g}"
        if lod_index > 0:
            mesh_name += f"_lod{lod_index}"
        obj, skipped = make_mesh_object(mesh_name, tri_indices, tri_transforms)
        skipped_after_weld += skipped
        if obj is None:
            continue
        obj["xplane_anim_part"] = "root" if parent_key is None else labels[parent_key]
        obj["xplane_anim_node"] = int(-1 if parent_key is None else parent_key)
        obj["xplane_manip_index"] = int(manip_index)
        obj["xplane_light_level_index"] = int(light_index)
        # 0.12.0 (C1/B1): the per-mesh hud_glass flag and the LOD
        # bucket vector (never all-False — see _set_lod_vector).
        if hud_glass:
            try:
                obj.xplane.hud_glass = True
            except Exception:
                pass
        if parsed.lods:
            _set_lod_vector(obj, (lod_index,))
        if draw_disabled:
            # 0.10.0: no-draw geometry (hidden click-spots, or hidden
            # geometry imported with "Include Hidden Geometry") is marked
            # but NEVER hidden in the viewport: XPlane2Blender 4.5.0 sets
            # export_animation_only from hide_viewport / visible_get()
            # (xplane_object.py:25-28, xplane_file.py:507-510), so a
            # hidden mesh exports its animation only and its triangles
            # are lost — C90B_cockpit re-exported 85,614 corners instead
            # of 119,502 with hide_viewport on.  The draw=False material
            # is what makes the mesh invisible in X-Plane; in Blender
            # the click-spots stay visible (and editable) as grey meshes.
            obj["xplane_draw_disabled"] = True
        if parent_key is not None:
            obj.parent = node_objects[parent_key]
        elif root_mesh is None:
            root_mesh = obj
        else:
            # Extra root-level buckets (a different manipulator or light
            # level): children of the root mesh.
            obj.parent = root_mesh
        if manip_index >= 0:
            applied = _apply_manipulator(
                obj, parsed.manipulators[manip_index], parsed.anim_nodes,
                rig_info, node_xform, parent_key, manip_warnings)
            obj["xplane_manip_type"] = applied
            manip_applied[applied] = manip_applied.get(applied, 0) + 1
            if applied != "unavailable":
                manip_applied_indices.add(manip_index)
        if light_index >= 0:
            if _apply_light_level(obj, parsed.light_levels[light_index]):
                obj["xplane_light_level"] = True
        mesh_objects.append(obj)

    # 0.11.0 (DESIGN-0.11 A3): the ATTR_poly_os reset XP2B cannot emit
    # (custom material attribute on every poly_os==0 bucket mesh when
    # any bucket in the file has poly_os > 0).
    if xp2b:
        _apply_poly_os_resets(mesh_objects, materials, parsed.material_specs)

    for warning in manip_warnings:
        print(f"X-Plane OBJ import: rig warning: {warning}")
    rig_warnings.extend(manip_warnings)

    if not mesh_objects and not parsed.lights and not parsed.emitters:
        raise XPlaneObjError("All triangles became degenerate during mesh construction.")

    # ---- root object ------------------------------------------------------
    root_is_empty = root_mesh is None
    if root_mesh is not None:
        active_obj = root_mesh
    else:
        # No root-level geometry in the OBJ (for example a gear file whose
        # triangles all live under keyed nodes): one Empty is the rig root.
        active_obj = bpy.data.objects.new(base_name, None)
        active_obj.empty_display_type = "PLAIN_AXES"
        active_obj.empty_display_size = root_empty_size
        collection.objects.link(active_obj)
        active_obj["xplane_source"] = filepath
        active_obj["xplane_obj_version"] = int(parsed.version)
        active_obj["xplane_triangle_count"] = 0
        active_obj["xplane_lods"] = ", ".join(f"{l.near:g}-{l.far:g}" for l in parsed.lods)
        active_obj["xplane_pose"] = "anim-native"
        active_obj["xplane_keyframe_blocks"] = int(parsed.keyframe_blocks)
        active_obj["xplane_evaluated_keyframe_blocks"] = int(parsed.evaluated_keyframe_blocks)
        active_obj["xplane_ground_keyframe_blocks"] = int(parsed.ground_keyframe_blocks)
        active_obj["xplane_hidden_included"] = bool(include_hidden)
        active_obj["xplane_anim_part"] = "root"
        active_obj["xplane_anim_node"] = -1
    # Both mesh and Empty roots must own all exported branches.
    for empty in node_objects.values():
        if empty.parent is None:
            empty.parent = active_obj

    # ---- lights -----------------------------------------------------------
    # 0.9.0: rest pose first — the carrier rest matrices below are the
    # Empties' actual rest world matrices, and the scene frame is
    # arbitrary on entry (a fresh scene sits at frame 1, where the
    # preview F-curves already evaluate away from rest).
    context.scene.frame_set(0)
    bpy.context.view_layer.update()
    carrier_rest_matrices = {
        index: empty.matrix_world.copy()
        for index, empty in node_objects.items()
    }
    root_rest_matrix = active_obj.matrix_world.copy()
    light_warnings: List[str] = []
    light_objects = _build_light_objects(
        parsed, node_objects, carrier_anc, node_xform,
        active_obj, collection, light_warnings,
        carrier_rest_matrices=carrier_rest_matrices,
        root_rest_matrix=root_rest_matrix)
    for warning in light_warnings:
        print(f"X-Plane OBJ import: rig warning: {warning}")
    rig_warnings.extend(light_warnings)

    # ---- particle emitters (0.10.0, PARTICLE-DESIGN §5.3) ---------------
    # Native Particle Emitter Empties only when the layer property can
    # be set in the same import (export compatibility on + XP2B
    # available + a .pss PARTICLE_SYSTEM + scene version >= 1130) —
    # name + layer property are set atomically, never one without the
    # other, or XP2B would cancel the whole export over a half-configured
    # emitter.  Otherwise the 0.9.0 reference markers + one warning.
    emitter_warnings: List[str] = []
    emitter_xp2b = False
    emitter_fallback_reason = ""
    if parsed.emitters:
        scene_version = 0
        try:
            scene_version = int(context.scene.xplane.version)
        except Exception:
            scene_version = 0
        if not export_compatibility or not _xp2b_available():
            emitter_fallback_reason = (
                f"{len(parsed.emitters)} particle emitter(s) kept as "
                "reference markers only (XPlane2Blender export "
                "compatibility is off or unavailable)")
        elif not parsed.particle_system:
            emitter_fallback_reason = (
                f"{len(parsed.emitters)} particle emitter(s) kept as "
                "reference markers only (no PARTICLE_SYSTEM line)")
        elif not parsed.particle_system.endswith(".pss"):
            emitter_fallback_reason = (
                f"{len(parsed.emitters)} particle emitter(s) kept as "
                "reference markers only (PARTICLE_SYSTEM "
                f"'{parsed.particle_system}' does not end in .pss)")
        elif scene_version < 1130:
            emitter_fallback_reason = (
                f"{len(parsed.emitters)} particle emitter(s) kept as "
                f"reference markers only (scene version {scene_version} "
                "is below 1130)")
        else:
            emitter_xp2b = True
    emitter_objects = _build_emitter_objects(
        parsed, node_objects, carrier_anc, node_xform,
        active_obj, collection,
        carrier_rest_matrices=carrier_rest_matrices,
        root_rest_matrix=root_rest_matrix,
        xp2b_path=emitter_xp2b,
        fallback_reason=emitter_fallback_reason,
        warnings=emitter_warnings)
    for warning in emitter_warnings:
        print(f"X-Plane OBJ import: rig warning: {warning}")
    rig_warnings.extend(emitter_warnings)

    # ---- VR/xpad magnets (0.10.0, DESIGN-0.10 §2.1) ----------------------
    # Native magnet Empties when the layer is cockpit (XP2B writes the
    # MAGNET lines back); verbatim carry on the file root otherwise.
    magnet_warnings: List[str] = []
    magnet_objects = _build_magnet_objects(
        parsed, node_objects, carrier_anc, node_xform,
        active_obj, collection, magnet_warnings, cockpit=cockpit,
        carrier_rest_matrices=carrier_rest_matrices,
        root_rest_matrix=root_rest_matrix)
    for warning in magnet_warnings:
        print(f"X-Plane OBJ import: rig warning: {warning}")
    rig_warnings.extend(magnet_warnings)

    # ---- landing-gear wheels (0.12.0, B3) -------------------------------
    wheel_warnings: List[str] = []
    wheel_objects = _build_wheel_objects(
        parsed, node_objects, carrier_anc, node_xform,
        active_obj, collection, wheel_warnings,
        carrier_rest_matrices=carrier_rest_matrices,
        root_rest_matrix=root_rest_matrix)
    for warning in wheel_warnings:
        print(f"X-Plane OBJ import: rig warning: {warning}")
    rig_warnings.extend(wheel_warnings)

    # ---- line meshes (0.12.0, B2) ----------------------------------------
    line_warnings: List[str] = []
    line_objects = _build_line_objects(
        parsed, node_objects, carrier_anc, node_xform,
        active_obj, collection, materials, line_warnings,
        carrier_rest_matrices=carrier_rest_matrices,
        root_rest_matrix=root_rest_matrix)
    for warning in line_warnings:
        print(f"X-Plane OBJ import: rig warning: {warning}")
    rig_warnings.extend(line_warnings)

    # ---- 0.9.0 rig post-processing ---------------------------------------
    # Rebase translation controls onto their meshes, collapse static
    # wrappers (usually a no-op).  The per-file root Empty stays at the
    # OBJ datum (0,0,0): it is the file anchor, and the exporter bakes
    # relative to it, so moving it would displace the scene without
    # changing the export (DESIGN-0.9 §2.2 was reverted for this
    # reason — see the note at the top of this section).  The ACF
    # placement offset, applied by the .acf operator after import_file()
    # returns, is the only transform ever applied to the root.
    rebased = _rebase_translation_controls(node_objects, active_obj)
    if rebased:
        print(f"X-Plane OBJ import: rebased {len(rebased)} translation "
              f"control(s) onto their meshes: {', '.join(rebased[:8])}"
              + (" ..." if len(rebased) > 8 else ""))
    collapsed = _collapse_static_wrappers(node_objects, active_obj)
    if collapsed:
        print(f"X-Plane OBJ import: collapsed {len(collapsed)} static "
              f"wrapper Empty(s)")
    # The rig-validation warnings must describe the final rig, so
    # re-validate after the post-processing (the validator only checks
    # F-curve frames and JSON, both invariant under the uniform key
    # shifts above, so in practice this adds nothing — it is a safety
    # net, not a second printout of the same warnings).
    for warning in _validate_rig_empties(node_objects, xp2b=xp2b):
        if warning not in rig_warnings:
            rig_warnings.append(warning)
            print(f"X-Plane OBJ import: rig warning: {warning}")

    # ---- optional XPlane2Blender export settings --------------------------
    compat_available = False
    compat_applied = False
    if export_compatibility:
        compat_available, compat_applied = _configure_export_compatibility(
            active_obj, base_name, parsed, materials, cockpit=cockpit
        )

    active_obj["xplane_animation_import"] = "beta"
    active_obj["xplane_animated_nodes"] = int(animated_nodes)
    active_obj["xplane_visibility_nodes"] = int(visibility_nodes)
    active_obj["xplane_manipulators"] = int(len(parsed.manipulators))
    active_obj["xplane_manipulators_applied"] = json.dumps(
        manip_applied, separators=(",", ":"))
    active_obj["xplane_manipulators_applied_indices"] = json.dumps(
        sorted(manip_applied_indices), separators=(",", ":"))
    active_obj["xplane_lights"] = int(len(parsed.lights))
    active_obj["xplane_light_levels"] = int(len(parsed.light_levels))
    active_obj["xplane_emitters"] = int(len(parsed.emitters))
    active_obj["xplane_magnets"] = int(len(parsed.magnets))
    active_obj["xplane_landing_gears"] = int(len(parsed.landing_gears))
    active_obj["xplane_lines"] = int(len(parsed.line_commands))
    active_obj["xplane_line_vertices"] = int(len(parsed.line_vertices))
    if parsed.particle_system:
        active_obj["xplane_particle_system"] = parsed.particle_system
        # 0.11.0 (B5): absolute source path of the .pss, so the
        # package-particles operator can find it after re-export.
        active_obj["xplane_particle_system_source"] = os.path.abspath(
            os.path.join(os.path.dirname(filepath), parsed.particle_system))
    active_obj["xplane_animation_source_nodes"] = int(max(0, total_nodes - 1))
    active_obj["xplane_animation_meshes"] = int(len(mesh_objects))
    active_obj["xplane_animation_empties"] = int(
        len(node_objects) + (1 if root_is_empty else 0)
    )
    active_obj["xplane_animation_actions"] = int(action_count)
    active_obj["xplane_animation_preview"] = (
        f"frame 0 = native pose (dataref 0); frames {ANIMATION_PREVIEW_FIRST_FRAME:g}-"
        f"{preview_last:g} sweep each dataref across its keyed range"
    )
    active_obj["xplane_animation_warnings"] = json.dumps(rig_warnings, separators=(",", ":"))
    # 0.9.0 rig post-processing (DESIGN-0.9): which controls were rebased
    # onto their meshes and what was collapsed.  The root Empty stays at
    # the OBJ datum — there is no root-centroid property anymore (§2.2
    # reverted: the root is the file anchor).
    active_obj["xplane_rebased_controls"] = int(len(rebased))
    active_obj["xplane_rebased_control_names"] = json.dumps(
        rebased, separators=(",", ":"))
    active_obj["xplane_collapsed_wrappers"] = int(len(collapsed))
    active_obj["xplane_animation_empty_size"] = float(control_empty_size)
    active_obj["xplane_animation_root_empty_size"] = float(root_empty_size)
    active_obj["xplane_animation_preview_last_frame"] = float(preview_last)
    active_obj["xplane_animation_datarefs"] = json.dumps(
        {dataref: [float(lo), float(hi)] for dataref, (lo, hi) in sorted(domains.items())},
        separators=(",", ":"),
    )
    if export_compatibility:
        active_obj["xplane_export_compatibility"] = (
            "applied" if compat_applied else ("unavailable" if not compat_available else "failed")
        )
        active_obj["xplane_export_datarefs"] = int(export_datarefs)
        active_obj["xplane_export_visibility_datarefs"] = int(export_visibility_datarefs)

    if animated_nodes > 0:
        scene = context.scene
        if scene.frame_end < int(preview_last):
            scene.frame_end = int(preview_last)
        if scene.frame_start > 0:
            scene.frame_start = 0
        scene.frame_set(0)

    return {
        "active_object": active_obj,
        "mesh": active_obj.data if active_obj.type == "MESH" else (
            mesh_objects[0].data if mesh_objects else None),
        "mesh_objects": mesh_objects,
        "empty_objects": list(node_objects.values()) + ([active_obj] if root_is_empty else []),
        "light_objects": light_objects,
        "emitter_objects": emitter_objects,
        "magnet_objects": magnet_objects,
        "wheel_objects": wheel_objects,
        "line_objects": line_objects,
        "skipped_after_weld": skipped_after_weld,
        "animated_nodes": animated_nodes,
        "visibility_nodes": visibility_nodes,
        "manipulator_count": len(parsed.manipulators),
        "manipulator_applied": manip_applied,
        "light_count": len(parsed.lights),
        "light_level_count": len(parsed.light_levels),
        "emitter_count": len(parsed.emitters),
        "emitter_xp2b": emitter_xp2b,
        "magnet_count": len(parsed.magnets),
        "landing_gear_count": len(parsed.landing_gears),
        "line_count": len(parsed.line_commands),
        "line_vertex_count": len(parsed.line_vertices),
        "action_count": action_count,
        "preview_last": preview_last,
        "export_compatibility_available": compat_available,
        "export_compatibility_applied": compat_applied,
        "export_datarefs": export_datarefs,
        "export_visibility_datarefs": export_visibility_datarefs,
    }


class _NoStaticMesh(XPlaneObjError):
    """Valid OBJ without mesh geometry requested by Static Model."""


def import_file(
    context,
    filepath: str,
    *,
    mesh_only: bool = False,
    use_textures: bool = True,
    apply_animation_pose: bool = True,
    include_hidden: bool = False,
    evaluate_keyframes: bool = False,
    animation_value: float = 0.0,
    import_animations: bool = False,
    export_compatibility: bool = True,
    automatic_identification: bool = False,
    acf_flags: Optional[int] = None,
    target_collection: Optional[bpy.types.Collection] = None,
    progress: Optional[object] = None,
) -> ImportResult:
    """Import an X-Plane OBJ8 file.

    ``mesh_only`` is the explicit Static Model preset. It suppresses wheel
    helpers and respects the hidden geometry checkbox even for click-spots.
    ``import_animations`` selects the beta rig: the static-pose options
    (``apply_animation_pose``, ``evaluate_keyframes``, ``animation_value``)
    only affect the default flattened mesh import; the rig always keeps the
    full keyed hierarchy with frame 0 as the native rest pose (every keyed
    block evaluated at dataref 0, exactly as the OBJ file stores it, with
    no gear ground-pose correction).
    ``export_compatibility`` (beta) additionally writes the XPlane2Blender
    root/layer/material properties (and, in rig mode, datarefs plus dataref
    F-curves) when the XPlane2Blender add-on is registered.

    0.8.0: ``automatic_identification`` (default False at the API level so
    existing scripts keep 0.7.0 behaviour; the operators default it True)
    decides rig/static, cockpit/aircraft layer and pose from the file
    itself (see ``_detect_import_settings``).  In auto mode the manual
    decided options (``import_animations``, ``apply_animation_pose``,
    ``evaluate_keyframes``, ``animation_value``) are not read at all.
    ``acf_flags`` is an .acf slot's ``_obj_flags``: bits 11/12 are the
    Tier-0 cockpit signal in an .acf context.
    Every import lands in ``<stem> / <file>.obj`` collections (created
    here, unless ``target_collection`` — the per-OBJ collection — is
    supplied by the .acf operator).
    0.8.1: ``progress`` is an optional callable ``progress(fraction)``
    (0.0–1.0 of this file) fed by the parser's line callback, so a
    caller can keep a progress bar moving during a large file.
    """
    if mesh_only and (automatic_identification or import_animations):
        raise ValueError("Static Model requires manual mode without a rig")
    filepath = os.path.abspath(filepath)

    def do_parse(hidden: bool):
        """Parse once (detection + the effective parse) with the given
        hidden-geometry flag.  Returns (parsed, rig_mode, detection,
        cockpit_override).  Factored out so the 0.11.0 hidden retry can
        re-run it with hidden geometry (A12) without duplicating the
        auto/manual branching."""
        _detection = None
        _cockpit_override: Optional[bool] = None
        if automatic_identification:
            # Detection parse first; if the decision is rig it is reused, if
            # static the file is parsed a second time with the 0.7.0 static
            # settings (parked pose).  The manual decided options are never
            # read in this branch.
            detection_parsed = parse_xplane_obj(
                filepath,
                include_hidden=hidden,
                apply_animation_pose=True,
                collect_animations=True,
                native_rest=True,
                progress=(lambda done, total: progress(done / total)
                          if progress is not None and total else None),
            )
            _detection = _detect_import_settings(
                detection_parsed, filepath, acf_flags=acf_flags)
            _cockpit_override = _detection.cockpit
            if _detection.rig:
                return detection_parsed, True, _detection, _cockpit_override
            _parsed = parse_xplane_obj(
                filepath,
                include_hidden=hidden,
                apply_animation_pose=True,
                animation_value=None,
                collect_animations=False,
                native_rest=False,
                progress=(lambda done, total: progress(done / total)
                          if progress is not None and total else None),
            )
            return _parsed, False, _detection, _cockpit_override
        _rig_mode = bool(import_animations)
        _parsed = parse_xplane_obj(
            filepath,
            include_hidden=hidden,
            preserve_clickspots=not mesh_only,
            apply_animation_pose=apply_animation_pose,
            animation_value=(float(animation_value) if evaluate_keyframes and not _rig_mode else None),
            collect_animations=_rig_mode,
            # Rig mode is native: frame 0 is the OBJ as written (dataref 0),
            # with no parked / gear ground-pose correction.  Static mode keeps
            # the parked pose, as before.
            native_rest=_rig_mode,
            progress=(lambda done, total: progress(done / total)
                      if progress is not None and total else None),
        )
        return _parsed, _rig_mode, None, None

    parsed, rig_mode, detection, cockpit_override = do_parse(include_hidden)
    # 0.11.0 (DESIGN-0.11 A12): few visible + many hidden triangles —
    # re-import with hidden geometry.  Trigger is rule 1 only, on
    # TOTAL hidden (skipped + already-emitted hidden — the same
    # ``hidden`` the warning callers pass; see should_retry_hidden:
    # the spec's \"skipped 6,556\" figure is total hidden, and rule 1
    # on skipped alone fires for nothing).  It fires for the plain
    # C172SP cockpit (4 visible + 6,556 hidden) and not for legitimate
    # cockpits (B738/B747/MD-80).  Gated on visible > 0 so the existing
    # 0-visible failure path (raise -> .acf except-retry) is unchanged,
    # and it never fires for lights/emitters-only files (hidden == 0).
    # With include_hidden=True the hidden triangles keep draw=False on
    # their materials, so XP2B re-exports them with ATTR_draw_disable —
    # still hidden in the sim; the retry is semantics-preserving.
    # 0.14.0 (C5): the 0-visible case gets its own retry — the XP12
    # Cessna_172SP_cockpit.obj has 0 visible triangles and 6,538 hidden
    # click-spot triangles carrying manipulators, which the single-OBJ
    # path refused while the .acf path retried and imported it.  The
    # two paths now agree: a file with no visible triangles but hidden
    # ones carrying manipulators is re-imported with hidden geometry
    # instead of raising.  Files with no hidden manipulators (lights /
    # emitters-only, or genuinely empty files) keep the raise.
    hidden_retried = False
    hidden_retry_message = ""
    if not include_hidden and not mesh_only:
        _visible = (parsed.emitted_triangles
                    - parsed.emitted_hidden_triangles)
        _hidden = (parsed.skipped_hidden_triangles
                   + parsed.emitted_hidden_triangles)
        if _visible > 0 and should_retry_hidden(_visible, _hidden):
            parsed, rig_mode, detection, cockpit_override = do_parse(True)
            # The re-parse was done with hidden geometry: the rest of
            # import_file (triangle check, xplane_hidden_included)
            # must see the effective setting, not the requested one.
            include_hidden = True
            hidden_retried = True
            hidden_retry_message = (
                "few visible, many hidden — re-imported with hidden "
                f"geometry ({_visible} visible + "
                f"{parsed.emitted_hidden_triangles} "
                "hidden triangles)")
            print(f"X-Plane OBJ import: {hidden_retry_message}")
        elif _visible == 0 and parsed.hidden_manip_triangles > 0:
            parsed, rig_mode, detection, cockpit_override = do_parse(True)
            include_hidden = True
            hidden_retried = True
            hidden_retry_message = (
                "no visible triangles — re-imported with hidden "
                f"geometry ({parsed.emitted_hidden_triangles} hidden "
                f"triangles, {parsed.hidden_manip_triangles} carrying "
                "manipulators)")
            print(f"X-Plane OBJ import: {hidden_retry_message}")
    # 0.7.0: a lights-only file (0 triangles, LIGHT_* lines) imports in rig
    # mode as a lights rig (no mesh).  Static mode keeps the error, with a
    # hint to use the rig.  0.8.1: same for an emitters-only file
    # (particles.obj: 0 triangles, EMITTER lines) — the rig imports it as
    # marker Empties, so an .acf import can show where the emitters are.
    # 0.10.0: "no importable triangles" means no VISIBLE triangles —
    # hidden click-spots alone do not count, so the .acf hidden-only
    # retry still fires for a file like the G1000 cockpit (0 visible +
    # 6,498 click-spot triangles + 20 skipped hidden ones) — but only
    # when hidden geometry is NOT requested: with include_hidden=True
    # the hidden triangles are importable meshes, so visible == 0 must
    # not raise (the retry re-imports exactly that way).
    visible_triangles = (parsed.emitted_triangles
                         - parsed.emitted_hidden_triangles)
    lights_only = bool(rig_mode and parsed.lights and visible_triangles <= 0)
    emitters_only = bool(rig_mode and not parsed.lights
                         and parsed.emitters and visible_triangles <= 0)
    if (((parsed.emitted_triangles <= 0
          or (not include_hidden and visible_triangles <= 0))
         or not parsed.face_materials)
            and not lights_only and not emitters_only):
        extra = ""
        if parsed.skipped_hidden_triangles:
            extra = (
                f" ({parsed.skipped_hidden_triangles} triangles are in the "
                "ATTR_draw_disable state; enable 'Include hidden geometry' to import them)"
            )
        if parsed.hidden_manip_triangles:
            extra += (
                f" ({parsed.hidden_manip_triangles} hidden triangles carry "
                "manipulators and import as no-draw click-spots)"
            )
        if parsed.skipped_lod_triangles:
            extra += f" ({parsed.skipped_lod_triangles} triangles are in secondary LODs)"
        if parsed.lights and not rig_mode:
            extra += (
                f" (the file has {len(parsed.lights)} light(s); enable "
                "'Automatic Configuration' to import them)"
            )
        if parsed.emitters:
            # 0.8.1: name the emitters in the error so the reason is
            # visible even in static mode (and in the .acf report, which
            # used to show a bare "failed" with no reason at all).
            extra += (
                f" (the file has {len(parsed.emitters)} particle emitter(s)"
                f"{' (' + parsed.particle_system + ')' if parsed.particle_system else ''}"
                "; enable 'Automatic Configuration' to import them as emitters)"
            )
        error = _NoStaticMesh if mesh_only else XPlaneObjError
        raise error(
            "The file contains no importable triangles in its main LOD" + extra + "."
        )

    name = os.path.splitext(os.path.basename(filepath))[0] or "XPlaneObject"

    # ---- collections (0.8.0) ---------------------------------------------
    # Every import lands in <stem> / <file>.obj, unless the caller supplied
    # the per-OBJ collection (the .acf operator builds the hierarchy
    # itself).  Collections are created only after the parse succeeded and
    # the triangle check passed, so a rejected file leaves nothing behind.
    # (A failure *during* the mesh/rig build — only reachable via
    # weld-degeneracy after the check — would leave the empty pair; the
    # .acf operator removes its own collections on per-object failure.)
    parent_collection = None
    if target_collection is None:
        parent_collection = _new_collection(name, context.scene.collection)
        obj_collection = _new_collection(
            os.path.basename(filepath), parent_collection)
    else:
        obj_collection = target_collection
    # The builders read the target collection off the context; give them a
    # shim pointing at the OBJ collection, leaving the caller's context
    # untouched.
    build_context = SimpleNamespace(scene=context.scene, collection=obj_collection)

    def record_auto_props(root_obj):
        # 0.8.0: the auto decision, on the imported root object (manual
        # mode records only that auto was off).
        if detection is not None:
            root_obj["xplane_auto_identification"] = True
            root_obj["xplane_auto_rig"] = bool(detection.rig)
            root_obj["xplane_auto_cockpit"] = bool(detection.cockpit)
            root_obj["xplane_auto_pose"] = detection.pose
            root_obj["xplane_auto_signals"] = json.dumps(
                detection.signals, separators=(",", ":"))
        else:
            root_obj["xplane_auto_identification"] = False

    # ---- materials -------------------------------------------------------
    resolver = TextureResolver(os.path.dirname(filepath))
    image_cache: Dict[str, bpy.types.Image] = {}
    missing = set()
    failures: List[str] = []
    materials: List[bpy.types.Material] = []
    for spec in parsed.material_specs:
        mat = _make_material(spec, name, resolver, image_cache, use_textures, missing, failures)
        materials.append(mat)

    if rig_mode:
        rig = _build_animated_objects(
            build_context,
            parsed,
            name,
            filepath,
            materials,
            include_hidden=include_hidden,
            export_compatibility=export_compatibility,
            cockpit=cockpit_override,
        )
        record_auto_props(rig["active_object"])
        return ImportResult(
            object=rig["active_object"],
            mesh=rig["mesh"],
            parsed=parsed,
            materials=materials,
            missing_textures=sorted(missing),
            failed_textures=failures,
            skipped_indexed_triangles=rig["skipped_after_weld"],
            animation_objects=rig["empty_objects"] + rig["mesh_objects"],
            animated_node_count=rig["animated_nodes"],
            visibility_node_count=rig["visibility_nodes"],
            manipulator_count=rig["manipulator_count"],
            manipulator_applied=rig["manipulator_applied"],
            light_count=rig["light_count"],
            light_level_count=rig["light_level_count"],
            light_objects=rig["light_objects"],
            emitter_count=rig["emitter_count"],
            emitter_objects=rig["emitter_objects"],
            emitter_xp2b=rig["emitter_xp2b"],
            magnet_count=rig["magnet_count"],
            magnet_objects=rig["magnet_objects"],
            landing_gear_count=rig["landing_gear_count"],
            wheel_objects=rig["wheel_objects"],
            line_count=rig["line_count"],
            line_objects=rig["line_objects"],
            animation_mesh_count=len(rig["mesh_objects"]),
            animation_action_count=rig["action_count"],
            animation_empty_count=len(rig["empty_objects"]),
            export_compatibility_applied=rig["export_compatibility_applied"],
            export_compatibility_available=(
                rig["export_compatibility_available"] or not export_compatibility
            ),
            export_visibility_datarefs=rig["export_visibility_datarefs"],
            auto_detection=detection,
            parent_collection=parent_collection,
            obj_collection=obj_collection,
            hidden_retried=hidden_retried,
            hidden_retry_message=hidden_retry_message,
        )

    xp2b_wanted = bool(export_compatibility) and _xp2b_available()

    # 0.11.0 (DESIGN-0.11 A2/A3/A4/A5/A8/A9): XPlane2Blender reads the
    # material state from a mesh object's slot-0 material only, so a
    # static import must split mixed batches into one mesh per
    # material-state key, exactly like the rig buckets — otherwise
    # every batch but the dominant one loses its hard / poly_os /
    # shadow / draped / solid_camera / region state on re-export.
    # The auto-mode attr_* synthetics caught this: the static path
    # built one mesh and only the dominant material survived.  The
    # split applies only when export compatibility is wanted (without
    # XP2B the per-face materials are all visible in Blender), and a
    # single-key file keeps the exact 0.10.0 single-mesh path.
    # 0.12.0 (B1/C1/C5/C3): the static key gains hud_glass / device /
    # luminance (per-material, like the rig buckets) and the LOD bucket
    # (per-triangle, so the group key is (state, lod)).
    # 0.14.2: the effective specular level joins the key — XP2B reads
    # one material per mesh, so batches at different levels in one
    # mesh would all export the dominant level (real file:
    # c172/cockpit_panel_G1000.obj, 7824 triangles at 1.0 + 804 at
    # 0.2).  Only that file in the 89-file suite has two levels, so
    # the split adds exactly one mesh there and none elsewhere.  The
    # _spec name suffix is added only when the file has two or more
    # distinct levels — a single-level file keeps its exact 0.14.1
    # mesh names.
    _spec_levels = {round(float(s.shiny), 4)
                    if getattr(s, "shiny_set", False)
                    else round(float(s.specular), 4)
                    for s in parsed.material_specs}
    _multi_spec_levels = len(_spec_levels) > 1

    def _static_state_key(spec):
        eff_specular = (round(float(spec.shiny), 4)
                        if getattr(spec, "shiny_set", False)
                        else round(float(spec.specular), 4))
        return ((spec.hard_surface, bool(spec.hard_deck)),
                int(spec.poly_os), bool(spec.shadow_local),
                bool(spec.draped), bool(spec.solid_camera),
                spec.cockpit_region,
                bool(getattr(spec, "hud_glass", False)),
                getattr(spec, "cockpit_device", None),
                getattr(spec, "cockpit_luminance", None),
                eff_specular)

    def _static_suffix(key):
        state, lod_index = key
        (hard_key, poly_os, shadow_local, draped, solid_camera,
         cockpit_region, hud_glass, device_key,
         cockpit_luminance, eff_specular) = state
        suffix = ""
        if hard_key[0]:
            suffix += f"_hard{hard_key[0]}"
            if hard_key[1]:
                suffix += "_deck"
        if poly_os:
            suffix += f"_os{poly_os}"
        if not shadow_local:
            suffix += "_noshadow"
        if draped:
            suffix += "_draped"
        if solid_camera:
            suffix += "_solidcam"
        if cockpit_region is not None:
            suffix += f"_region{cockpit_region}"
        if hud_glass:
            suffix += "_hud"
        if device_key is not None:
            suffix += f"_dev{_device_suffix(device_key[0])}"
        # 0.14.2: only when the file splits on specular at all (see the
        # note above _static_state_key), so single-level mesh names
        # stay exactly as in 0.14.1.
        if eff_specular and _multi_spec_levels:
            suffix += f"_spec{eff_specular:g}"
        if lod_index > 0:
            suffix += f"_lod{lod_index}"
        return suffix

    if xp2b_wanted and parsed.face_materials:
        groups: Dict[Tuple, List[int]] = {}
        for tri_index in range(len(parsed.face_materials)):
            spec = parsed.material_specs[int(parsed.face_materials[tri_index])]
            lod_index = (int(parsed.lod_tri[tri_index])
                         if tri_index < len(parsed.lod_tri) else 0)
            groups.setdefault((_static_state_key(spec), lod_index), []).append(tri_index)
    else:
        groups = {(((None, False), 0, True, False, False, None,
                    False, None, None, 0.0), 0):
                  list(range(len(parsed.face_materials)))}
    # Default key first, so the plain mesh keeps the base name and
    # becomes the root object; the rest sort like the rig buckets.
    ordered_groups = sorted(
        groups,
        key=lambda k: (k[0][0][0] or "", k[0][0][1], k[0][1], not k[0][2],
                       k[0][3], k[0][4],
                       k[0][5] is not None, k[0][5] if k[0][5] is not None else -1,
                       k[0][6],
                       k[0][7] is not None, k[0][7][0] if k[0][7] is not None else "",
                       k[0][8] is not None, k[0][8] if k[0][8] is not None else -1,
                       k[0][9], k[1]),
    )

    def make_static_mesh(mesh_name, tri_indices):
        vertices, loop_vertices, uvs, normals, face_mats, skipped = (
            _build_blender_mesh_data(parsed, tri_indices))
        ntri = len(face_mats)
        if ntri <= 0:
            return None, None, skipped
        nloops = ntri * 3
        # XPlane2Blender exports one material per mesh object (slot 0):
        # put the dominant material there when export compatibility is
        # requested.
        if xp2b_wanted:
            order, face_mats = _dominant_material_order(face_mats, len(materials))
        else:
            order = list(range(len(materials)))

        mesh = bpy.data.meshes.new(mesh_name)
        mesh.vertices.add(len(vertices) // 3)
        mesh.vertices.foreach_set("co", vertices)
        mesh.loops.add(nloops)
        mesh.loops.foreach_set("vertex_index", loop_vertices)
        mesh.polygons.add(ntri)
        mesh.polygons.foreach_set("loop_start", array("i", range(0, nloops, 3)))
        mesh.polygons.foreach_set("loop_total", array("i", [3]) * ntri)
        mesh.polygons.foreach_set("material_index", face_mats)
        # 0.11.0 (DESIGN-0.11 A11): use_smooth per face from the batch's
        # shade state — see make_mesh_object in the rig builder.
        smooth = array(
            "b",
            [0 if parsed.material_specs[
                order[int(m)] if int(m) < len(order) else 0].shade == "flat"
             else 1 for m in face_mats],
        ) if xp2b_wanted else array(
            "b",
            [0 if parsed.material_specs[int(m)].shade == "flat" else 1
             for m in face_mats],
        )
        mesh.polygons.foreach_set("use_smooth", smooth)
        # 0.11.0 (SPEED-AUDIT H1): no calc_edges — same experiment as
        # make_mesh_object above (byte-identical, crash-free).
        mesh.update()

        uv_layer = mesh.uv_layers.new(name="UVMap")
        uv_layer.data.foreach_set("uv", uvs)

        # Normals are already converted to Blender's coordinate system and are
        # supplied per loop (preserving hard edges and animated-part rotations).
        # 0.8.1: float64 (N, 3) array instead of a tuple list (see
        # make_mesh_object — a float32 array segfaults Blender 4.1.1, and the
        # call must follow mesh.update()).
        # compat: see make_mesh_object — on 3.6/4.0 use_auto_smooth must
        # be on for the split normals to take effect (B3).
        if _np is not None:
            compat.set_custom_normals(
                mesh,
                _np.frombuffer(normals, dtype=_np.float32)
                .astype(_np.float64).reshape(-1, 3))
        else:
            normal_tuples = [
                (normals[i], normals[i + 1], normals[i + 2])
                for i in range(0, nloops * 3, 3)
            ]
            compat.set_custom_normals(mesh, normal_tuples)
        mesh.update()
        for mat_index in order:
            mesh.materials.append(materials[mat_index])

        obj = bpy.data.objects.new(mesh_name, mesh)
        build_context.collection.objects.link(obj)
        obj["xplane_source"] = filepath
        obj["xplane_obj_version"] = int(parsed.version)
        obj["xplane_triangle_count"] = int(ntri)
        obj["xplane_lods"] = ", ".join(f"{l.near:g}-{l.far:g}" for l in parsed.lods)
        if not apply_animation_pose:
            obj["xplane_pose"] = "none"
        elif evaluate_keyframes:
            obj["xplane_pose"] = f"dataref={float(animation_value):g}"
        else:
            obj["xplane_pose"] = "rest"
        obj["xplane_keyframe_blocks"] = int(parsed.keyframe_blocks)
        obj["xplane_evaluated_keyframe_blocks"] = int(parsed.evaluated_keyframe_blocks)
        obj["xplane_ground_keyframe_blocks"] = int(parsed.ground_keyframe_blocks)
        obj["xplane_hidden_included"] = bool(include_hidden)
        return obj, mesh, skipped

    mesh_objects: List[bpy.types.Object] = []
    skipped_after_weld = 0
    obj = None
    mesh = None
    for key in ordered_groups:
        group_obj, group_mesh, skipped = make_static_mesh(
            name + _static_suffix(key), groups[key])
        skipped_after_weld += skipped
        if group_obj is None:
            continue
        # 0.12.0 (C1/B1): the per-mesh hud_glass flag and the LOD
        # bucket vector (never all-False — see _set_lod_vector).
        state, lod_index = key
        if state[6]:
            try:
                group_obj.xplane.hud_glass = True
            except Exception:
                pass
        if parsed.lods:
            _set_lod_vector(group_obj, (lod_index,))
        mesh_objects.append(group_obj)
        if obj is None:
            obj, mesh = group_obj, group_mesh
        else:
            # Extra split meshes are children of the root mesh (same
            # as the rig's extra root buckets): XPlane2Blender exports
            # the root object and its children, so unparented siblings
            # in the collection would be silently dropped from the
            # export.  All transforms are identity, so the baked
            # geometry is unchanged.
            group_obj.parent = obj
    if obj is None or mesh is None:
        raise XPlaneObjError("All triangles became degenerate during mesh construction.")

    # 0.11.0 (DESIGN-0.11 A3): the ATTR_poly_os reset XP2B cannot emit
    # (static mode: every split mesh's slot-0 material).
    if xp2b_wanted:
        _apply_poly_os_resets(mesh_objects, materials, parsed.material_specs)

    # 0.12.0 (B2/B3): line meshes and wheel Empties in static mode —
    # the VLINE rows are already matrix-stack-posed into the file
    # frame, so the builders run with rig_mode=False and a single
    # identity node transform; everything parents under the root mesh.
    static_warnings: List[str] = []
    wheel_objects = [] if mesh_only else _build_wheel_objects(
        parsed, {}, [None], [_xform12(Matrix.Identity(4))],
        obj, build_context.collection, static_warnings,
        root_rest_matrix=obj.matrix_world.copy())
    line_objects = _build_line_objects(
        parsed, {}, [None], [_xform12(Matrix.Identity(4))],
        obj, build_context.collection, materials, static_warnings,
        root_rest_matrix=obj.matrix_world.copy(), rig_mode=False)
    for warning in static_warnings:
        print(f"X-Plane OBJ import: static warning: {warning}")
    obj["xplane_landing_gears"] = int(len(parsed.landing_gears))
    obj["xplane_lines"] = int(len(parsed.line_commands))
    obj["xplane_line_vertices"] = int(len(parsed.line_vertices))

    compat_available = False
    compat_applied = False
    if export_compatibility:
        compat_available, compat_applied = _configure_export_compatibility(
            obj, name, parsed, materials, cockpit=cockpit_override
        )
        obj["xplane_export_compatibility"] = (
            "applied" if compat_applied else ("unavailable" if not compat_available else "failed")
        )
        obj["xplane_export_datarefs"] = 0

    record_auto_props(obj)
    return ImportResult(
        object=obj,
        mesh=mesh,
        parsed=parsed,
        materials=materials,
        missing_textures=sorted(missing),
        failed_textures=failures,
        skipped_indexed_triangles=skipped_after_weld,
        landing_gear_count=len(parsed.landing_gears),
        wheel_objects=wheel_objects,
        line_count=len(parsed.line_commands),
        line_objects=line_objects,
        export_compatibility_applied=compat_applied,
        export_compatibility_available=(compat_available or not export_compatibility),
        auto_detection=detection,
        parent_collection=parent_collection,
        obj_collection=obj_collection,
        hidden_retried=hidden_retried,
        hidden_retry_message=hidden_retry_message,
    )


# ---------------------------------------------------------------------------
# Operator and menu entry
# ---------------------------------------------------------------------------

def _light_warning_lines(obj) -> List[str]:
    """Loud 0.9.0 light warnings from an imported root's rig warnings.

    Only the LIGHT_NAMED param-def, LIGHT_PARAM short-list and
    LIGHT_SPILL_CUSTOM alpha warnings: the import report must show
    them, not bury them in the console-only rig warnings (a param-def
    LIGHT_NAMED cancels the whole XPlane2Blender export in the real
    UI; a short LIGHT_PARAM does the same; a spill alpha != 1 never
    roundtrips).
    """
    try:
        warnings = json.loads(obj.get("xplane_animation_warnings", "[]"))
    except Exception:
        return []
    return [w for w in warnings
            if isinstance(w, str)
            and ("LIGHT_NAMED" in w or "LIGHT_SPILL_CUSTOM" in w
                 or "LIGHT_PARAM" in w)]


def _auto_report_lines(detection) -> List[str]:
    """Report block for automatic identification (DETECTION-DESIGN.md §3.4).

    ``detection`` is the :class:`DetectionResult` from ``import_file``
    (``None`` in manual mode).  Returns the block lines, warnings included.
    """
    if detection is None:
        return ["Automatic identification: off (manual options used)"]
    rig_text = "rig" if detection.rig else "static"
    reasons = detection.signals[0].split(": ", 1)[1] if detection.signals else ""
    layer = "cockpit" if detection.cockpit else "aircraft"
    layer_reason = (
        detection.signals[1].split(": ", 1)[1]
        if len(detection.signals) > 1 else "no cockpit signal")
    parts = [f"{rig_text} ({reasons})", f"{layer} layer ({layer_reason})"]
    if detection.lights:
        parts.append(
            f"{detection.lights} light{'s' if detection.lights != 1 else ''}")
    if detection.manipulators:
        parts.append(
            f"{detection.manipulators} manipulator"
            f"{'s' if detection.manipulators != 1 else ''}")
    if detection.light_levels:
        parts.append(
            f"{detection.light_levels} light level"
            f"{'s' if detection.light_levels != 1 else ''}")
    pose = ("native (frame 0 = dataref 0)" if detection.pose == "native"
            else "parked (gear down, dataref 0)")
    parts.append(f"pose: {pose}")
    lines = ["Automatic identification: " + " · ".join(parts)]
    lines.extend(detection.warnings)
    return lines


def _static_model(operator):
    return not operator.automatic_identification and not operator.import_animations


def _draw_import_settings(operator, *, aircraft):
    """Shared file browser and redo layout for Blender 4.1."""
    layout = operator.layout
    layout.use_property_split = False
    layout.use_property_decorate = False

    def section(prop, title):
        expanded = getattr(operator, prop)
        box = layout.box()
        box.prop(operator, prop, text=title, emboss=False,
                 icon="TRIA_DOWN" if expanded else "TRIA_RIGHT")
        return box.column(align=True) if expanded else None

    settings = layout.column(align=True)
    settings.prop(operator, "automatic_identification")
    if not operator.automatic_identification:
        # Invert the existing rig flag so scripts and saved presets stay compatible.
        settings.prop(operator, "import_animations", text="Static Model", invert_checkbox=True)

    geometry = section("show_geometry", "Geometry & Materials")
    if geometry is not None:
        geometry.prop(operator, "use_textures")
        geometry.prop(operator, "include_hidden")

    if _static_model(operator) and not aircraft:
        return
    options = section("show_options", "Aircraft" if aircraft else "Additional Options")
    if options is not None:
        if aircraft:
            options.prop(operator, "place_by_acf_offsets")
            options.prop(operator, "include_unreferenced")
        if not _static_model(operator):
            options.prop(operator, "import_vrconfig")



class IMPORT_SCENE_OT_xplane_obj(Operator, ImportHelper):
    """Import an X-Plane OBJ8 model with its materials and textures"""

    bl_idname = "import_scene.xplane_obj"
    bl_label = "Import X-Plane OBJ (.obj)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".obj"
    filter_glob: StringProperty(default="*.obj", options={"HIDDEN"})

    # 0.8.0: automatic identification, default ON.  When ON, the decided
    # options below (import_animations, apply_animation_pose,
    # evaluate_keyframes, animation_value) are hidden — not greyed out —
    # and their stored values are ignored by import_file().
    automatic_identification: BoolProperty(
        name="Automatic Configuration",
        description="Detect rig, pose and cockpit settings per OBJ. Turn off to choose Static Model",
        default=True,
    )
    use_textures: BoolProperty(
        name="Materials & Textures",
        description="Load TEXTURE, TEXTURE_LIT and TEXTURE_NORMAL and build Blender materials",
        default=True,
    )
    apply_animation_pose: BoolProperty(
        options={"HIDDEN", "SKIP_SAVE"},
        name="Apply Static Animation Placement",
        description=(
            "Default import only (ignored when 'Import Animations as Rig' is on): "
            "apply ANIM_trans/ANIM_rotate transforms and pose keyframed blocks "
            "at dataref 0 (parked static pose, gear down with doors open and "
            "compressed oleo) so animated parts land where X-Plane draws them. "
            "Leave on unless debugging raw OBJ coordinates"
        ),
        default=True,
    )
    evaluate_keyframes: BoolProperty(
        options={"HIDDEN", "SKIP_SAVE"},
        name="Evaluate Keyframed Animations",
        description=(
            "Default import only (ignored when 'Import Animations as Rig' is on). "
            "Off: parked static pose (every keyed block evaluated at dataref 0; "
            "gear datarefs posed down with doors open and compressed oleo). "
            "On: evaluate every keyed block at the dataref value below without "
            "the gear ground override (e.g. 0 = gear up / controls neutral, "
            "1 = gear down / controls fully deployed)"
        ),
        default=False,
    )
    animation_value: FloatProperty(
        options={"HIDDEN", "SKIP_SAVE"},
        name="Keyframe Dataref Value",
        description=(
            "Default import only (ignored when 'Import Animations as Rig' is on): "
            "dataref value used to evaluate keyframed animation blocks when enabled"
        ),
        default=0.0,
    )
    include_hidden: BoolProperty(
        name="Include Hidden Geometry",
        description=(
            "Also import triangles inside ATTR_draw_disable blocks "
            "(usually invisible click/camera helper geometry)"
        ),
        default=False,
    )
    import_animations: BoolProperty(
        options={"SKIP_SAVE"},
        name="Import Animations as Rig (Beta)",
        description="Static Model imports meshes without animation or helpers. Uncheck Static Model to force a rig",
        default=False,
    )
    import_vrconfig: BoolProperty(
        name="Import VR Configuration",
        description=(
            "Read the _vrconfig.txt found in the OBJ's folder (or its "
            "parent folders) into a reference-only collection with one "
            "camera per VR hotspot. Off: the file is skipped entirely — "
            "no collection, no xplane_vrconfig_* properties. The "
            "vrconfig is never exported"
        ),
        default=True,
    )

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    show_geometry: BoolProperty(name="Geometry & Materials", default=True, options={"SKIP_SAVE"})
    show_options: BoolProperty(name="Options", default=True, options={"SKIP_SAVE"})

    def draw(self, context):
        _draw_import_settings(self, aircraft=False)

    def execute(self, context):
        mesh_only = _static_model(self)
        try:
            result = import_file(
                context,
                self.filepath,
                mesh_only=mesh_only,
                use_textures=self.use_textures,
                apply_animation_pose=self.apply_animation_pose,
                include_hidden=self.include_hidden,
                evaluate_keyframes=self.evaluate_keyframes,
                animation_value=self.animation_value,
                import_animations=self.import_animations,
                automatic_identification=self.automatic_identification,
            )
        except XPlaneObjError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except Exception as exc:  # let Blender show a traceback in the console
            self.report({"ERROR"}, f"X-Plane OBJ import failed: {exc}")
            raise

        obj = result.object
        for other in context.view_layer.objects:
            try:
                other.select_set(False)
            except Exception:
                pass
        # The Timeline defaults to showing keys of selected objects only.
        for control in result.animation_objects:
            if control.get("xplane_animated"):
                control.select_set(True)
        obj.select_set(True)
        context.view_layer.objects.active = obj

        parsed = result.parsed
        # 0.14.0: the single-OBJ _vrconfig.txt (reference-only, sibling
        # collection) — the file is found in the OBJ's folder, the
        # manipulator blocks resolve against this OBJ's own
        # manipulators, and there is no .acf CG (zero origin offset).
        # Never aborts the import.  Off by the import_vrconfig option.
        vrconfig_info = None
        if self.import_vrconfig and not mesh_only:
            vr_path = None
            try:
                from . import vrconfig as _vrconfig_mod
                vr_path = _vrconfig_mod.find_for_obj(self.filepath)
                if vr_path is not None:
                    vrconfig_info = _build_vrconfig(
                        context, vr_path, None,
                        [(result.object, result.parsed.manipulators)],
                        True)
            except Exception as exc:  # noqa: BLE001 - warn-and-continue
                print(f"[X-Plane OBJ Import] vrconfig step failed: {exc}")
                vrconfig_info = {"present": True,
                                 "name": (os.path.basename(vr_path)
                                          if vr_path else "vrconfig"),
                                 "unreadable": f"build failed ({exc})"}
        count_text = str(
            result.skipped_indexed_triangles
            and (parsed.emitted_triangles - result.skipped_indexed_triangles)
            or parsed.emitted_triangles
        )
        lines = [
            f"Imported {obj.name}: {count_text} triangles, "
            f"{len(result.materials)} material(s)",
        ]
        # 0.8.0: the automatic-identification block goes right after the
        # "Imported ..." line (or the one "off" line in manual mode).
        if mesh_only:
            lines.append("Static Model: mesh geometry only")
        else:
            lines.extend(_auto_report_lines(result.auto_detection))
        if parsed.collect_animations:
            preview_last = obj.get("xplane_animation_preview_last_frame", 100.0)
            lines.append(
                f"animation rig (beta): {result.animated_node_count} animated Empty(s), "
                f"{result.animation_mesh_count} mesh object(s), "
                f"{result.animation_action_count} Action(s), "
                f"{result.animation_empty_count} Empty(s) in total; "
                f"frame 0 = native pose (dataref 0), frames 1-{preview_last:g} = dataref preview"
            )
            if result.visibility_node_count:
                lines.append(
                    f"visibility: {result.visibility_node_count} visibility Empty(s), "
                    f"{result.export_visibility_datarefs} show/hide dataref(s)"
                )
            if result.manipulator_count:
                applied = ", ".join(
                    f"{t}: {n}" for t, n in sorted(result.manipulator_applied.items()))
                lines.append(
                    f"manipulators: {result.manipulator_count} record(s) "
                    f"({applied})"
                )
            if result.light_count or result.light_level_count:
                lines.append(
                    f"lights: {result.light_count} LIGHT record(s), "
                    f"{result.light_level_count} light level(s)"
                )
            if result.magnet_count:
                lines.append(
                    f"magnets: {result.magnet_count} MAGNET record(s)"
                )
            if result.emitter_count:
                if result.emitter_xp2b:
                    lines.append(
                        f"emitters: {result.emitter_count} Particle "
                        "Emitter(s) (exports via XPlane2Blender)"
                    )
                else:
                    lines.append(
                        f"emitters: {result.emitter_count} particle "
                        "emitter marker(s) only (particle effects are not "
                        "imported)"
                    )
        if not parsed.collect_animations:
            skipped = []
            if parsed.visibility_lines:
                skipped.append(f"{parsed.visibility_lines} ANIM_hide/show rule(s)")
            if parsed.manipulator_lines:
                skipped.append(f"{parsed.manipulator_lines} manipulator line(s)")
            if parsed.light_lines:
                skipped.append(f"{parsed.light_lines} light line(s)")
            if parsed.light_levels:
                # 0.8.0: the static "dropped" line did not mention light
                # levels (they only survive in rig mode, like the rest).
                skipped.append(f"{len(parsed.light_levels)} light level(s)")
            if parsed.magnets:
                # 0.10.0: magnets only survive in rig mode, like the rest.
                skipped.append(f"{len(parsed.magnets)} magnet(s)")
            if parsed.emitters:
                skipped.append(f"{len(parsed.emitters)} particle emitter(s)")
            if skipped:
                lines.append(
                    "static import only: " + ", ".join(skipped) +
                    " — enable 'Automatic Configuration' to keep them"
                )
        # 0.14.0: export compatibility is automatic — no option, no
        # "requested" wording.  The notice line below says what
        # happened on this import.
        if result.export_compatibility_applied:
            if parsed.collect_animations:
                lines.append(
                    "XPlane2Blender export compatibility (beta): root/layer/materials "
                    f"configured with {int(obj.get('xplane_export_datarefs', 0))} "
                    "animated dataref(s); ready for File > Export > X-Plane Obj"
                )
            else:
                lines.append(
                    "XPlane2Blender export compatibility (beta): root/layer/materials "
                    "configured (static mesh; enable 'Automatic Configuration' to keep datarefs)"
                )
        elif result.export_compatibility_available:
            lines.append(
                "XPlane2Blender export compatibility: configuration failed; "
                "see the System Console"
            )
        compat_level, compat_notice = _export_compat_notice()
        lines.append(compat_notice)
        lines.extend(_vrconfig_report_lines(vrconfig_info))
        if parsed.lods:
            lines.append("LOD: " + ", ".join(f"{l.near:g}-{l.far:g} m" for l in parsed.lods))
        if parsed.skipped_lod_triangles:
            lines.append(f"secondary LOD triangles skipped: {parsed.skipped_lod_triangles}")
        if parsed.keyframe_blocks:
            if parsed.collect_animations:
                lines.append(
                    f"keyframed animation blocks kept as rig keys: "
                    f"{parsed.keyframe_blocks} (frame 0 = native pose, dataref 0; "
                    f"{parsed.ground_keyframe_blocks} ground-pose blocks, not applied in rig mode)"
                )
            elif self.evaluate_keyframes:
                lines.append(
                    f"keyframed animation blocks posed at dataref={self.animation_value:g}: "
                    f"{parsed.evaluated_keyframe_blocks} of {parsed.keyframe_blocks}"
                )
            elif parsed.evaluated_keyframe_blocks:
                detail = f" ({parsed.ground_keyframe_blocks} parked/ground pose)" if parsed.ground_keyframe_blocks else ""
                lines.append(
                    f"keyframed animation blocks posed at rest (dataref 0): "
                    f"{parsed.evaluated_keyframe_blocks} of {parsed.keyframe_blocks}{detail}"
                )
            else:
                lines.append(
                    f"keyframed animation blocks left in raw pose: {parsed.keyframe_blocks} "
                    "(animation pose disabled)"
                )
        if parsed.skipped_hidden_triangles:
            lines.append(f"hidden (ATTR_draw_disable) triangles skipped: {parsed.skipped_hidden_triangles}")
        if parsed.hidden_manip_triangles and parsed.emitted_hidden_triangles:
            lines.append(
                f"hidden click-spot triangles imported as no-draw "
                f"(ATTR_draw_disable): {parsed.hidden_manip_triangles}")
        # 0.9.0: few visible + many hidden triangles (plain C172 cockpit:
        # 4 visible + 6,556 hidden) gets a loud warning, not just a count.
        # 0.10.0: visible = emitted minus emitted-hidden; hidden = skipped
        # hidden plus emitted-hidden (click-spots included).
        hidden_warning = hidden_triangle_warning(
            parsed.emitted_triangles - parsed.emitted_hidden_triangles,
            parsed.skipped_hidden_triangles + parsed.emitted_hidden_triangles)
        if hidden_warning:
            lines.append("WARNING: " + hidden_warning)
        # 0.11.0 (A12): the retry sentence, when it fired.
        if result.hidden_retried:
            lines.append(result.hidden_retry_message)
        for warning in _light_warning_lines(obj):
            lines.append("WARNING: " + warning)
        if parsed.skipped_degenerate_triangles or result.skipped_indexed_triangles:
            lines.append(
                "degenerate triangles skipped: "
                f"{parsed.skipped_degenerate_triangles + result.skipped_indexed_triangles}"
            )
        if parsed.skipped_invalid_triangles:
            lines.append(f"invalid triangles skipped: {parsed.skipped_invalid_triangles}")
        if result.missing_textures:
            lines.append("missing textures: " + ", ".join(result.missing_textures[:6]))
            if len(result.missing_textures) > 6:
                lines.append(f"... and {len(result.missing_textures) - 6} more")
        if result.failed_textures:
            lines.append("unreadable textures: " + ", ".join(result.failed_textures[:6]))
        if parsed.unknown_commands:
            top = sorted(parsed.unknown_commands.items(), key=lambda kv: -kv[1])[:6]
            lines.append("unknown commands ignored: " + ", ".join(f"{k} ({n})" for k, n in top))
        if parsed.warnings:
            lines.append(f"parser warnings: {len(parsed.warnings)} (see System Console)")

        summary = "\n".join(lines)
        print("[X-Plane OBJ Import]\n" + summary)
        if parsed.warnings:
            for warning in parsed.warnings[:30]:
                print("[X-Plane OBJ Import][warning] " + warning)
        if result.missing_textures or result.failed_textures or parsed.unknown_commands \
                or compat_level == "WARNING" or hidden_warning \
                or _light_warning_lines(obj):
            self.report({"WARNING"}, " | ".join(lines))
        else:
            self.report({"INFO"}, " | ".join(lines[:2]))
        return {"FINISHED"}


def _build_acf_lights(acf, aircraft_collection):
    """Create Blender LIGHT objects for the .acf ``_lite`` entries (0.8.1).

    Aircraft-level lights: they belong to the .acf, not to any OBJ, so
    they import as reference-only lights in an "ACF Lights" collection
    directly under the aircraft collection — never inside an OBJ
    collection (which is an export layer).  As a second layer, when
    XPlane2Blender is registered the light's xp2b type is set to
    "nonexporting", so the exporter skips it even if the collection is
    moved into an export layer.  They are NOT exported with any OBJ:
    the .acf has no writer in XPlane2Blender, and there is no OBJ to
    write them into.

    Mapping: landing/taxi -> SPOT (spot_size from width in degrees,
    default 30 deg), beacon_rotate/nav_*/strobe -> POINT.  Position is
    the _v10_att_*_acf_prt_ref offset in feet, converted to metres and
    to Blender axes (x, -z, y) — the same axis map as
    acf_offset_matrix.  Direction: the the/psi/phi rotation uses the
    same Rx(the) @ Ry(psi) @ Rz(phi) convention as the slot offsets
    (assumption — _lite documents no direction convention of its own);
    the spot's local -Z is aimed along the rotated forward axis.  In
    aircraft axes forward is (0, 0, -1), which is (0, 1, 0) in Blender
    axes, so the direction is the second column of the Blender-space
    rotation from acf_offset_matrix.  Energy is a rough proxy (range in
    feet -> metres); the .acf carries no photometric power.
    """
    lights = []
    if not acf.lights:
        return lights
    collection = _get_or_create_child(aircraft_collection, "ACF Lights")
    for entry in acf.lights:
        lite_type = (entry.lite_type or "").lower()
        if lite_type in ("landing", "taxi"):
            blender_type = "SPOT"
        else:
            blender_type = "POINT"
        data = bpy.data.lights.new(
            f"_lite_{entry.index}_{entry.lite_type}", blender_type)
        data.color = (max(0.0, min(1.0, entry.rgb[0])),
                      max(0.0, min(1.0, entry.rgb[1])),
                      max(0.0, min(1.0, entry.rgb[2])))
        # Rough proxy for range: the .acf has no photometric power.
        data.energy = max(entry.dist, 10.0) * 0.3048
        if blender_type == "SPOT":
            width = entry.width if entry.width > 0 else 30.0
            data.spot_size = math.radians(width)
        obj = bpy.data.objects.new(data.name, data)
        collection.objects.link(obj)
        x, y, z = entry.position
        obj.location = (x * 0.3048, -z * 0.3048, y * 0.3048)
        if blender_type == "SPOT":
            rot = acf_offset_matrix(0.0, 0.0, 0.0, *entry.rotation)
            direction = Vector((rot[1], rot[5], rot[9]))
            if direction.length > 1e-9:
                obj.rotation_mode = "QUATERNION"
                obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")
        try:
            obj["xplane_acf_lite"] = True
            obj["xplane_acf_lite_type"] = entry.lite_type
            obj["xplane_acf_lite_index"] = int(entry.index)
            obj["xplane_acf_lite_part"] = int(entry.part)
            obj["xplane_acf_lite_width"] = float(entry.width)
            obj["xplane_acf_lite_dist"] = float(entry.dist)
            obj["xplane_acf_lite_hide"] = int(entry.hide)
        except Exception:
            pass
        # Second layer of export defence (the first is the collection
        # placement): mark the light non-exporting in XPlane2Blender.
        if _xp2b_available():
            try:
                data.xplane.type = "nonexporting"
            except Exception:
                pass
        lights.append(obj)
    return lights


# ---------------------------------------------------------------------------
# _vrconfig.txt (0.13.0, DESIGN-vrconfig.md)
# ---------------------------------------------------------------------------

_VR_CUBE_VERTS = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                  (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
_VR_CUBE_FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                  (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
_VR_BLUE = (0.041, 0.242, 0.578, 1.0)  # #3887c7 in linear RGB
_VR_LENS = 18.0  # cosmetic: a lens this wide previews a seat roughly
#                 # the way a VR headset sees it; nothing about it
#                 # reaches the file.


def _vrconfig_aabb_material():
    """The shared translucent-blue material for hotspot AABB boxes."""
    mat = bpy.data.materials.get("VR hotspot volume")
    if mat is not None:
        return mat
    mat = bpy.data.materials.new("VR hotspot volume")
    try:
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.22, 0.6, 1.0, 1.0)
            bsdf.inputs["Alpha"].default_value = 0.15
    except Exception:
        pass
    return mat


def _vrconfig_box(collection, name, size, centre, material):
    """An axis-aligned wire box for one hotspot AABB.

    ``size`` is in X-Plane order (x, y, z); the mesh is built in
    Blender axes, which swap the last two — X-Plane (x, y, z) is
    Blender (x, -z, y) — so a hotspot 0.6 m wide and 0.2 m tall is
    0.6 x 0.6 x 0.2 in the mesh.
    """
    sx, sy, sz = size[0], size[2], size[1]
    hx, hy, hz = (max(sx, 1e-4) / 2.0, max(sy, 1e-4) / 2.0,
                  max(sz, 1e-4) / 2.0)
    verts = [(x * hx, y * hy, z * hz) for x, y, z in _VR_CUBE_VERTS]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], _VR_CUBE_FACES)
    mesh.update()
    if material is not None:
        mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = centre
    # Solid mode ignores material alpha, so the volume is drawn as a
    # wireframe there and as a translucent box in a rendered view.
    obj.display_type = "WIRE"
    obj.show_in_front = True
    obj.color = _VR_BLUE
    collection.objects.link(obj)
    return obj


def _drop_previous_vrconfig(context, name):
    """Remove a previous import's vrconfig collection (E14).

    Without this, importing the same .acf twice stacks two
    collections pointing at one file.  Only the cameras/boxes this
    build creates are removed — they are never shared.
    """
    scene_collection = context.scene.collection
    for child in list(scene_collection.children):
        if child.name != name:
            continue
        for obj in list(child.objects):
            try:
                child.objects.unlink(obj)
                bpy.data.objects.remove(obj)
            except Exception:
                pass
        try:
            scene_collection.children.unlink(child)
            bpy.data.collections.remove(child)
        except Exception:
            pass
        return True
    return False


def _build_vrconfig(context, vr_path, cg, manip_sources,
                    place_by_acf_offsets):
    """Read the aircraft's ``_vrconfig.txt`` into a reference-only collection.

    0.13.0 (DESIGN-vrconfig.md): preservation is read + store + report
    only — no write-back, no editing UI, no XP2B changes.  The
    collection is a *sibling* of the aircraft collection (child of the
    scene collection), named ``<stem>_vrconfig.txt`` with the blue tag:
    outside every exportable root, so no CAMERA or box can leak into
    an exported OBJ, and unaffected by per-file placement.  One CAMERA
    per hotspot at the eye point (STANDING raised by a 1.70 m eye
    height — a preview-only convention; the stored ``xplane_vr_xyz``
    keeps the file's feet position), lens 18; one wire box mesh per
    parsed AABB.  Manipulator blocks resolve against the manipulators
    the import already applied, at per-file granularity (the resolved
    source is the per-OBJ root object).

    0.14.0: ``vr_path`` is the resolved file (``vrconfig.find`` for an
    .acf, ``vrconfig.find_for_obj`` for a single OBJ) and ``cg`` is the
    aircraft CG in feet from the .acf — ``None`` on the single-OBJ
    path, where the CG origin falls back to a zero offset (see
    ``VrConfig.origin``).

    ``manip_sources`` is a list of ``(root_object, parsed.manipulators)``
    pairs collected during the .acf loop (a single pair on the
    single-OBJ path).  Returns a report dict, or None when
    ``vr_path`` is None (the file is optional per spec — absence is
    silent, not a warning).  Never raises: any failure is reported in
    the dict as ``unreadable`` and the import continues without it.
    """
    from . import vrconfig

    if vr_path is None:
        return None
    stem = os.path.basename(vr_path)
    try:
        vr = vrconfig.parse(vr_path)
    except Exception as exc:  # noqa: BLE001 - warn-and-continue, always
        return {"present": True, "name": stem,
                "unreadable": f"could not be read ({exc})"}
    if not vr.header_valid:
        return {"present": True, "name": stem,
                "unreadable": "header is not A / 1100 / VRCONFIG"}

    origin = vr.origin(cg)
    _drop_previous_vrconfig(context, stem)
    collection = bpy.data.collections.new(stem)
    context.scene.collection.children.link(collection)
    _set_collection_tag(collection, COLLECTION_TAG_VR)

    # Per-file manipulator index: the source label is the root object
    # name (unique in Blender), so resolve() can tag the root.
    roots_by_name = {}
    index_pairs = []
    for root_obj, manipulators in manip_sources:
        roots_by_name[root_obj.name] = root_obj
        for manip in manipulators:
            index_pairs.append((root_obj.name, manip))
    index = vrconfig.manip_index(index_pairs)
    unresolved = vrconfig.resolve(vr, index)

    material = _vrconfig_aabb_material()
    hotspot_entries = []
    for hotspot in vr.hotspots:
        cam_name = hotspot.name or "Hotspot"
        cam_obj = None
        box_obj = None
        if hotspot.xyz is not None:
            eye_bl = vrconfig.to_bl(vr.hotspot_xyz(hotspot, origin))
            data = bpy.data.cameras.new(cam_name)
            data.lens = _VR_LENS
            data.clip_start = 0.01
            cam_obj = bpy.data.objects.new(cam_name, data)
            cam_obj.location = eye_bl
            forward, _up = vrconfig.view_vectors(
                hotspot.psi, hotspot.the, hotspot.phi)
            cam_obj.rotation_mode = "QUATERNION"
            cam_obj.rotation_quaternion = Vector(
                vrconfig.to_bl(forward)).to_track_quat("-Z", "Y")
            collection.objects.link(cam_obj)
            try:
                cam_obj["xplane_vr_hotspot"] = hotspot.name
                cam_obj["xplane_vr_kind"] = hotspot.kind
                cam_obj["xplane_vr_xyz"] = [float(v) for v in hotspot.xyz]
                cam_obj["xplane_vr_angles"] = [
                    float(hotspot.psi), float(hotspot.the), float(hotspot.phi)]
                if hotspot.aabb is not None:
                    cam_obj["xplane_vr_aabb"] = [float(v) for v in hotspot.aabb]
                cam_obj["xplane_vr_block"] = "\n".join(hotspot.lines)
            except Exception:
                pass
        if hotspot.aabb is not None:
            # The AABB is in aircraft coordinates, like PRESET_XYZ, so
            # it takes the same origin offset before the axis map.
            centre_aircraft = tuple(
                c + o for c, o in zip(hotspot.centre, origin["offset"]))
            box_obj = _vrconfig_box(
                collection, f"{cam_name} [AABB]", hotspot.size,
                vrconfig.to_bl(centre_aircraft), material)
            try:
                box_obj["xplane_vr_hotspot"] = hotspot.name
                box_obj["xplane_vr_aabb"] = [float(v) for v in hotspot.aabb]
            except Exception:
                pass
        hotspot_entries.append({
            "name": hotspot.name, "kind": hotspot.kind,
            "xyz": ([float(v) for v in hotspot.xyz]
                    if hotspot.xyz is not None else None),
            "aabb": ([float(v) for v in hotspot.aabb]
                     if hotspot.aabb is not None else None),
            "angles": [float(hotspot.psi), float(hotspot.the),
                       float(hotspot.phi)],
            "camera": cam_obj.name if cam_obj is not None else None,
            "box": box_obj.name if box_obj is not None else None,
            "block": "\n".join(hotspot.lines),
        })

    manip_entries = []
    for manip in vr.manips:
        for root_name in manip.sources:
            root_obj = roots_by_name.get(root_name)
            if root_obj is None:
                continue
            try:
                tags = json.loads(root_obj.get("xplane_vr_manips", "[]"))
            except Exception:
                tags = []
            tag = manip.type + (f" {manip.a}" if manip.a else "")
            if tag not in tags:
                tags.append(tag)
            try:
                root_obj["xplane_vr_manips"] = json.dumps(
                    tags, separators=(",", ":"))
            except Exception:
                pass
        manip_entries.append({
            "type": manip.type, "a": manip.a, "b": manip.b,
            "tooltip": manip.tooltip, "action": manip.action,
            "params": {
                "deg_per_action": manip.deg_per_action,
                "switch_threshold": (list(manip.switch_threshold)
                                     if manip.switch_threshold is not None
                                     else None),
                "flags": list(manip.flags),
                "yoke": manip.yoke, "joystick": manip.joystick,
            },
            "objects": list(manip.sources),
            "block": "\n".join(manip.lines),
        })

    try:
        collection["xplane_vrconfig_source"] = os.path.abspath(vr_path)
        collection["xplane_vrconfig_text"] = vr.text()
        collection["xplane_vrconfig_origin"] = json.dumps(
            {"kind": origin["kind"],
             "offset": [float(v) for v in origin["offset"]],
             "note": origin["note"]}, separators=(",", ":"))
        collection["xplane_vrconfig_hotspots"] = json.dumps(
            hotspot_entries, separators=(",", ":"))
        collection["xplane_vrconfig_manips"] = json.dumps(
            manip_entries, separators=(",", ":"))
        collection["xplane_vrconfig_unresolved"] = json.dumps(
            [{"type": m.type, "a": m.a, "b": m.b} for m in unresolved],
            separators=(",", ":"))
        collection["xplane_vrconfig_unknown"] = json.dumps(
            [{"line": line_no, "text": text} for line_no, text in vr.unknown],
            separators=(",", ":"))
    except Exception:
        pass

    return {
        "present": True, "name": stem, "unreadable": None,
        "hotspots": len(vr.hotspots), "manips": len(vr.manips),
        "unresolved": [{"type": m.type, "a": m.a, "b": m.b}
                       for m in unresolved],
        "warnings": list(vr.warnings),
        "unknown_count": len(vr.unknown),
        "origin_kind": origin["kind"],
        "placement_note": bool(vr.hotspots and not place_by_acf_offsets),
    }


def _vrconfig_report_lines(vrconfig_info):
    """Report lines for a built vrconfig (0.14.0).

    Shared by the single-OBJ and .acf operators so both reports say
    the same thing.  Returns [] when no vrconfig was built (option
    off, or no file found).  The unreadable line is included here;
    the .acf caller additionally records it in its ``ignored`` list.
    """
    if vrconfig_info is None:
        return []
    # §4.4).  Absence is silent — the file is optional per spec.
    if vrconfig_info.get("unreadable"):
        return [
            f"WARNING {vrconfig_info['name']} present but could not "
            f"be read ({vrconfig_info['unreadable']}); continuing "
            "without it"]
    lines = []
    unresolved = vrconfig_info["unresolved"]
    lines.append(
        f"{vrconfig_info['name']}: {vrconfig_info['hotspots']} "
        f"hotspot(s), {vrconfig_info['manips']} manipulator "
        f"block(s), {len(unresolved)} unresolved, "
        f"origin {vrconfig_info['origin_kind']} (not exported "
        "with any OBJ)")
    if unresolved:
        shown = "; ".join(
            f"{u['type']} {u['a'] or ''} {u['b'] or ''}".strip()
            for u in unresolved[:3])
        more = (f" and {len(unresolved) - 3} more"
                if len(unresolved) > 3 else "")
        lines.append(
            f"WARNING vrconfig unresolved manipulator(s) "
            f"({len(unresolved)}): {shown}{more}")
    if vrconfig_info["warnings"]:
        shown = "; ".join(vrconfig_info["warnings"][:3])
        more = (f" and {len(vrconfig_info['warnings']) - 3} more"
                if len(vrconfig_info["warnings"]) > 3 else "")
        lines.append(
            f"vrconfig warnings ({len(vrconfig_info['warnings'])}): "
            f"{shown}{more}")
    if vrconfig_info["unknown_count"]:
        lines.append(
            f"vrconfig unknown directive(s): "
            f"{vrconfig_info['unknown_count']} (kept in "
            "xplane_vrconfig_unknown)")
    if vrconfig_info["placement_note"]:
        lines.append(
            "vrconfig hotspots are in the aircraft frame; turn "
            "on Place objects by .acf offsets to line them up")
    return lines


class IMPORT_SCENE_OT_xplane_acf(Operator, ImportHelper):
    """Import a whole X-Plane aircraft (.acf) with all its attached OBJs"""

    bl_idname = "import_scene.xplane_acf"
    bl_label = "Import X-Plane Aircraft (.acf)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".acf"
    filter_glob: StringProperty(default="*.acf", options={"HIDDEN"})

    automatic_identification: BoolProperty(
        name="Automatic Configuration",
        description="Detect rig, pose and cockpit settings per OBJ. Turn off to choose Static Model",
        default=True,
    )
    use_textures: BoolProperty(
        name="Materials & Textures",
        description="Load TEXTURE, TEXTURE_LIT and TEXTURE_NORMAL and build Blender materials",
        default=True,
    )
    include_hidden: BoolProperty(
        name="Include Hidden Geometry",
        description=(
            "Also import triangles inside ATTR_draw_disable blocks "
            "(usually invisible click/camera helper geometry)"
        ),
        default=False,
    )
    import_animations: BoolProperty(
        options={"SKIP_SAVE"},
        name="Import Animations as Rig (Beta)",
        description="Static Model imports meshes without animation or helpers. Uncheck Static Model to force a rig",
        default=False,
    )
    apply_animation_pose: BoolProperty(
        options={"HIDDEN", "SKIP_SAVE"},
        name="Apply Static Animation Placement",
        description=(
            "Default import only (ignored when 'Import Animations as Rig' is on): "
            "apply ANIM_trans/ANIM_rotate transforms and pose keyframed blocks "
            "at dataref 0 (parked static pose, gear down with doors open and "
            "compressed oleo) so animated parts land where X-Plane draws them"
        ),
        default=True,
    )
    evaluate_keyframes: BoolProperty(
        options={"HIDDEN", "SKIP_SAVE"},
        name="Evaluate Keyframed Animations",
        description=(
            "Default import only (ignored when 'Import Animations as Rig' is on). "
            "Off: parked static pose. On: evaluate every keyed block at the "
            "dataref value below without the gear ground override"
        ),
        default=False,
    )
    animation_value: FloatProperty(
        options={"HIDDEN", "SKIP_SAVE"},
        name="Keyframe Dataref Value",
        description=(
            "Default import only (ignored when 'Import Animations as Rig' is on): "
            "dataref value used to evaluate keyframed animation blocks when enabled"
        ),
        default=0.0,
    )
    import_vrconfig: BoolProperty(
        name="Import VR Configuration",
        description=(
            "Read the aircraft's _vrconfig.txt (next to the .acf) into a "
            "reference-only collection with one camera per VR hotspot. "
            "Off: the file is skipped entirely — no collection, no "
            "xplane_vrconfig_* properties. The vrconfig is never exported"
        ),
        default=True,
    )
    place_by_acf_offsets: BoolProperty(
        name="Apply ACF Placement",
        description=(
            "Move each object by its .acf reference-point offset (feet, "
            "aircraft axes) so the aircraft lines up as in X-Plane. "
            "Display only. The offset cancels during XPlane2Blender export"
        ),
        default=True,
    )
    include_unreferenced: BoolProperty(
        name="Include Unreferenced Objects",
        description=(
            "Also import *.obj files found in the aircraft folder that no "
            ".acf slot references (e.g. the F-14's F-14D_hud_image.obj, a "
            "legacy HUD quad X-Plane 12 never loads but which still ships "
            "in the aircraft folder). They are imported as normal objects "
            "and reported separately, so the re-exported aircraft is "
            "complete. Off: they are skipped with a report line"
        ),
        default=True,
    )

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    show_geometry: BoolProperty(name="Geometry & Materials", default=True, options={"SKIP_SAVE"})
    show_options: BoolProperty(name="Options", default=True, options={"SKIP_SAVE"})

    def draw(self, context):
        _draw_import_settings(self, aircraft=True)

    def execute(self, context):
        mesh_only = _static_model(self)
        try:
            acf = parse_acf(self.filepath)
        except XPlaneObjError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except Exception as exc:  # let Blender show a traceback in the console
            self.report({"ERROR"}, f"X-Plane .acf import failed: {exc}")
            raise
        unique = acf.unique_slots
        acf_name = os.path.basename(self.filepath)
        # 0.14.1 (FIX-B): unreferenced OBJs in the aircraft folder
        # (parse_acf.unreferenced) are imported as synthetic slots
        # (slot -1: no .acf placement, no flags) so the roundtrip is
        # complete; they are reported separately below.
        work_slots = list(unique)
        orphan_imported: List[str] = []
        if self.include_unreferenced and acf.unreferenced:
            aircraft_dir = os.path.dirname(acf.path)
            for orphan_path in acf.unreferenced:
                work_slots.append(AcfSlot(
                    slot=-1,
                    raw_path=os.path.relpath(orphan_path, aircraft_dir),
                    resolved_path=orphan_path,
                ))
        if not work_slots:
            detail = ""
            if acf.missing:
                detail = f" ({len(acf.missing)} missing: " + ", ".join(acf.missing[:4]) + ")"
            self.report({"ERROR"},
                        f"No importable objects found in {acf_name}{detail}")
            return {"CANCELLED"}

        aircraft_stem = os.path.splitext(acf_name)[0]
        aircraft_collection = _new_collection(aircraft_stem, context.scene.collection)
        aircraft_collection["xplane_acf_source"] = acf_name

        wm = context.window_manager
        try:
            # 0.8.1: 0-1000 scale so the per-file progress callback can
            # move the bar fractionally inside a large file (a single
            # 737 file used to hold the bar still for seconds).
            wm.progress_begin(0, 1000)
        except Exception:
            pass
        imported = 0
        failed: List[str] = []
        hidden_retried: List[str] = []
        hidden_warnings: List[str] = []
        light_warnings: List[str] = []
        emitter_files: List[str] = []
        emitter_xp2b_files: List[str] = []
        # 0.10.0: manipulator accounting (ERROR-HUNT #1b) and hidden
        # click-spot files.
        manip_counts: List[str] = []
        total_manip_parsed = 0
        total_manip_applied = 0
        hidden_manip_files: List[str] = []
        # 0.13.0: per-file manipulator sources for the _vrconfig.txt
        # resolve (root object + parsed manipulators, import order).
        vrconfig_manip_sources = []
        # 0.10.0: parser warnings per file (ERROR-HUNT #4 — the .acf
        # report never showed them).
        parser_warnings: List[str] = []
        total_parser_warnings = 0
        skipped_wreckage = 0
        skipped_static = []
        prefill_count = 0
        total_triangles = 0
        hide_dataref_count = 0
        rotation_warn = False
        prefill_collection = None
        try:
            for index, slot in enumerate(work_slots):
                slots = acf.slots_for_path(slot.resolved_path)
                flags = acf.combined_flags(slot.resolved_path)
                is_wreckage = bool(flags & ACF_FLAG_WRECKAGE)
                is_prefill = bool(flags & ACF_FLAG_PREFILL)
                is_cockpit = bool(flags & ACF_COCKPIT_BITS)
                if is_wreckage:
                    skipped_wreckage += 1
                    continue
                if is_prefill:
                    if prefill_collection is None:
                        prefill_collection = _get_or_create_child(
                            aircraft_collection, "Prefill")
                        _set_collection_tag(
                            prefill_collection, COLLECTION_TAG_PREFILL)
                    obj_parent = prefill_collection
                else:
                    obj_parent = aircraft_collection
                obj_collection = _new_collection(
                    os.path.basename(slot.resolved_path), obj_parent)
                obj_collection["xplane_acf_source"] = acf_name
                obj_collection["xplane_acf_slot"] = int(slot.slot)
                if slot.slot < 0:
                    # 0.14.1 (FIX-B): unreferenced file, no .acf slot.
                    obj_collection["xplane_acf_unreferenced"] = True
                obj_collection["xplane_acf_flags"] = int(flags)
                obj_collection["xplane_acf_slots"] = json.dumps(
                    [s.slot for s in slots], separators=(",", ":"))
                hide = next((s.hide_dataref for s in slots if s.hide_dataref), "")
                if hide:
                    obj_collection["xplane_acf_hide_dataref"] = hide
                    hide_dataref_count += 1
                if is_cockpit:
                    _set_collection_tag(obj_collection, COLLECTION_TAG_COCKPIT)
                elif is_prefill:
                    _set_collection_tag(obj_collection, COLLECTION_TAG_PREFILL)
                def _progress(frac, _index=index):
                    # 0.8.1: fractional progress inside this file.
                    try:
                        wm.progress_update(int(
                            (_index + max(0.0, min(1.0, frac)))
                            / len(work_slots) * 1000))
                    except Exception:
                        pass

                try:
                    print(f"[X-Plane .acf import] {index + 1}/{len(work_slots)}: "
                          f"slot {slot.slot} {os.path.basename(slot.resolved_path)}")
                    result = import_file(
                        context,
                        slot.resolved_path,
                        mesh_only=mesh_only,
                        use_textures=self.use_textures,
                        apply_animation_pose=self.apply_animation_pose,
                        include_hidden=self.include_hidden,
                        evaluate_keyframes=self.evaluate_keyframes,
                        animation_value=self.animation_value,
                        import_animations=self.import_animations,
                        automatic_identification=self.automatic_identification,
                        acf_flags=flags,
                        target_collection=obj_collection,
                        progress=_progress,
                    )
                except _NoStaticMesh:
                    skipped_static.append(os.path.basename(slot.resolved_path))
                    bpy.data.collections.remove(obj_collection)
                    continue
                except Exception as exc:
                    # One object's failure must not abort the aircraft:
                    # warn, remove the empty collection, continue.
                    # 0.8.1: hidden-only files (the whole G1000 cockpit is
                    # ATTR_draw_disable) are retried with hidden geometry
                    # instead of failing — the retry only fires when a
                    # hidden-enabled re-parse finds importable triangles.
                    retried = False
                    if (not mesh_only and isinstance(exc, XPlaneObjError)
                            and "no importable triangles" in str(exc)
                            and not self.include_hidden):
                        try:
                            probe = parse_xplane_obj(
                                slot.resolved_path,
                                include_hidden=True,
                                collect_animations=True,
                                native_rest=True,
                            )
                        except Exception:
                            probe = None
                        if probe is not None and probe.emitted_triangles > 0:
                            try:
                                result = import_file(
                                    context,
                                    slot.resolved_path,
                                    mesh_only=mesh_only,
                                    use_textures=self.use_textures,
                                    apply_animation_pose=self.apply_animation_pose,
                                    include_hidden=True,
                                    evaluate_keyframes=self.evaluate_keyframes,
                                    animation_value=self.animation_value,
                                    import_animations=self.import_animations,
                                    automatic_identification=self.automatic_identification,
                                    acf_flags=flags,
                                    target_collection=obj_collection,
                                    progress=_progress,
                                )
                                retried = True
                                hidden_retried.append(
                                    f"slot {slot.slot} "
                                    f"{os.path.basename(slot.resolved_path)} "
                                    f"({probe.emitted_triangles} hidden "
                                    "triangles)")
                            except Exception as exc2:
                                exc = exc2
                    if not retried:
                        print(f"[X-Plane .acf import] FAILED slot {slot.slot} "
                              f"{slot.raw_path}: {exc}")
                        # 0.8.1: the real reason, not a bare "failed".
                        failed.append(
                            f"slot {slot.slot} {slot.raw_path}: {exc}")
                        try:
                            obj_parent.children.unlink(obj_collection)
                            bpy.data.collections.remove(obj_collection)
                        except Exception:
                            pass
                        continue
                imported += 1
                # 0.13.0: keep the per-file manipulator source for the
                # _vrconfig.txt resolve (built after the lights step).
                vrconfig_manip_sources.append(
                    (result.object, result.parsed.manipulators))
                # 0.11.0 (A12): the single-OBJ retry already ran inside
                # import_file; surface it here with the distinct
                # message so the .acf report names the slot.
                if result.hidden_retried:
                    hidden_retried.append(
                        f"slot {slot.slot} "
                        f"{os.path.basename(slot.resolved_path)} "
                        f"({result.hidden_retry_message})")
                total_triangles += int(result.parsed.emitted_triangles)
                # 0.10.0: manipulator accounting (ERROR-HUNT #1b) — the
                # .acf report never mentioned manipulators, so 92.5% of
                # cockpit manipulators were lost with no trace.  Count
                # distinct manipulator records applied, not mesh objects.
                manip_parsed = int(result.object.get("xplane_manipulators", 0))
                try:
                    manip_applied_indices = json.loads(
                        result.object.get(
                            "xplane_manipulators_applied_indices", "[]"))
                except Exception:
                    manip_applied_indices = []
                manip_applied = (len(manip_applied_indices)
                                 if isinstance(manip_applied_indices, list)
                                 else 0)
                if manip_parsed:
                    manip_counts.append(
                        f"{os.path.basename(slot.resolved_path)}: "
                        f"{manip_applied}/{manip_parsed} manipulators applied")
                total_manip_parsed += manip_parsed
                total_manip_applied += manip_applied
                if result.parsed.hidden_manip_triangles:
                    hidden_manip_files.append(
                        f"{os.path.basename(slot.resolved_path)}: "
                        f"{result.parsed.hidden_manip_triangles} hidden "
                        "click-spot triangle(s) imported as no-draw")
                # 0.9.0: few visible + many hidden triangles (plain C172
                # cockpit: 4 visible + 6,556 hidden), and loud light
                # warnings, per file — the .acf report used to hide them.
                hidden_warning = hidden_triangle_warning(
                    result.parsed.emitted_triangles
                    - result.parsed.emitted_hidden_triangles,
                    result.parsed.skipped_hidden_triangles
                    + result.parsed.emitted_hidden_triangles)
                if hidden_warning:
                    hidden_warnings.append(
                        f"{os.path.basename(slot.resolved_path)}: "
                        f"WARNING: {hidden_warning}")
                for warning in _light_warning_lines(result.object):
                    light_warnings.append(
                        f"{os.path.basename(slot.resolved_path)}: "
                        f"WARNING: {warning}")
                # 0.10.0: parser warnings per file (ERROR-HUNT #4).
                if result.parsed.warnings:
                    total_parser_warnings += len(result.parsed.warnings)
                    for warning in result.parsed.warnings:
                        parser_warnings.append(
                            f"{os.path.basename(slot.resolved_path)}: {warning}")
                if (result.parsed.emitted_triangles <= 0
                        and result.emitter_count > 0):
                    # 0.10.0: native Particle Emitters vs reference
                    # markers (PARTICLE-DESIGN §5.3 step 4).
                    if result.emitter_xp2b:
                        emitter_xp2b_files.append(
                            f"{os.path.basename(slot.resolved_path)} "
                            f"({result.emitter_count} emitter(s), "
                            f"{result.parsed.particle_system})")
                    else:
                        emitter_files.append(
                            f"{os.path.basename(slot.resolved_path)} "
                            f"({result.emitter_count} emitter marker(s))")
                if is_prefill:
                    prefill_count += 1
                    # 0.14.1 (FIX-B): the Prefill collection stays in
                    # the view layer now (excluding it drops the file
                    # from the export); show its meshes as wireframe
                    # so the mask does not hide the cockpit.
                    _set_wireframe_display(result.object)
                if slot.slot < 0:
                    orphan_imported.append(
                        os.path.basename(slot.resolved_path))
                if self.place_by_acf_offsets and slot.slot >= 0:
                    # The kept (lowest) slot's offset; duplicate slots of
                    # the same file share it in practice (C172: all zero).
                    # Synthetic (unreferenced) slots have no offset.
                    if _apply_acf_placement(result.object, slot):
                        result.object["xplane_acf_source"] = acf_name
                        if slot.rotation != (0.0, 0.0, 0.0):
                            rotation_warn = True
                try:
                    wm.progress_update(int((index + 1) / len(work_slots) * 1000))
                except Exception:
                    pass
        finally:
            try:
                wm.progress_end()
            except Exception:
                pass

        # 0.8.1: aircraft-level _lite lights (reference-only).
        acf_lights = [] if mesh_only else _build_acf_lights(acf, aircraft_collection)

        # 0.13.0: the aircraft's _vrconfig.txt (reference-only, sibling
        # collection) — built last, after all objects are in, so the
        # manip blocks can resolve.  Never aborts the .acf import.
        # 0.14.0: gated on the import_vrconfig option (default on).
        vrconfig_info = None
        if self.import_vrconfig and not mesh_only:
            try:
                from . import vrconfig as _vrconfig_mod
                vrconfig_info = _build_vrconfig(
                    context, _vrconfig_mod.find(acf.path), acf.cg,
                    vrconfig_manip_sources, self.place_by_acf_offsets)
            except Exception as exc:  # noqa: BLE001 - warn-and-continue
                print(f"[X-Plane .acf import] vrconfig step failed: {exc}")
                vrconfig_info = {"present": True,
                                 "name": aircraft_stem + "_vrconfig.txt",
                                 "unreadable": f"build failed ({exc})"}


        unique_note = f"{len(unique)} unique file(s)"
        if orphan_imported:
            lines = [
                f"Imported {imported} object(s) from {acf_name} "
                f"({len(unique)} unique slot file(s) + "
                f"{len(orphan_imported)} unreferenced), "
                f"{total_triangles} triangles, "
                f"{imported} OBJ collection(s)",
            ]
        else:
            lines = [
                f"Imported {imported} of {len(acf.slots)} object(s) from {acf_name} "
                f"({unique_note}), {total_triangles} triangles, "
                f"{imported} OBJ collection(s)",
            ]
        if mesh_only:
            lines.append("Static Model: mesh geometry only")
            if skipped_static:
                lines.append(f"Skipped {len(skipped_static)} OBJ(s) without requested mesh geometry: "
                             + ", ".join(skipped_static))
        if len(acf.slots) != len(unique):
            lines.append(
                f"{len(acf.slots) - len(unique)} duplicate slot(s) share a file; "
                "imported once per file with all slots' flags")
        if acf.missing:
            shown = ", ".join(acf.missing[:4])
            more = (f" and {len(acf.missing) - 4} more"
                    if len(acf.missing) > 4 else "")
            lines.append(f"missing files ({len(acf.missing)}): {shown}{more}")
        if failed:
            shown = "; ".join(failed[:4])
            more = (f" and {len(failed) - 4} more" if len(failed) > 4 else "")
            lines.append(f"failed ({len(failed)}): {shown}{more}")
        if orphan_imported:
            shown = ", ".join(orphan_imported[:4])
            more = (f" and {len(orphan_imported) - 4} more"
                    if len(orphan_imported) > 4 else "")
            lines.append(
                f"{len(orphan_imported)} unreferenced OBJ(s) in the "
                "aircraft folder (not listed in the .acf), imported "
                f"anyway: {shown}{more}")
        if not self.include_unreferenced and acf.unreferenced:
            shown = ", ".join(
                os.path.basename(p) for p in acf.unreferenced[:4])
            more = (f" and {len(acf.unreferenced) - 4} more"
                    if len(acf.unreferenced) > 4 else "")
            lines.append(
                f"{len(acf.unreferenced)} unreferenced OBJ(s) in the "
                "aircraft folder skipped ('Include unreferenced "
                f"objects' off): {shown}{more}")
        if hidden_retried:
            shown = "; ".join(hidden_retried[:4])
            more = (f" and {len(hidden_retried) - 4} more"
                    if len(hidden_retried) > 4 else "")
            lines.append(
                f"imported with hidden geometry ({len(hidden_retried)}): "
                f"{shown}{more} (all triangles ATTR_draw_disable; "
                "enable 'Include Hidden Geometry' to import them directly)")
        if hidden_warnings:
            shown = "; ".join(hidden_warnings[:4])
            more = (f" and {len(hidden_warnings) - 4} more"
                    if len(hidden_warnings) > 4 else "")
            lines.append(
                f"few visible triangles, many hidden ({len(hidden_warnings)}): "
                f"{shown}{more}")
        if total_manip_parsed:
            lines.append(
                f"manipulators applied: {total_manip_applied}/"
                f"{total_manip_parsed} parsed")
            if total_manip_applied < total_manip_parsed:
                shown = "; ".join(manip_counts[:4])
                more = (f" and {len(manip_counts) - 4} more"
                        if len(manip_counts) > 4 else "")
                lines.append(f"manipulators by file: {shown}{more}")
        if hidden_manip_files:
            shown = "; ".join(hidden_manip_files[:4])
            more = (f" and {len(hidden_manip_files) - 4} more"
                    if len(hidden_manip_files) > 4 else "")
            lines.append(
                f"hidden click-spots imported as no-draw "
                f"({len(hidden_manip_files)}): {shown}{more}")
        if light_warnings:
            shown = "; ".join(light_warnings[:4])
            more = (f" and {len(light_warnings) - 4} more"
                    if len(light_warnings) > 4 else "")
            lines.append(f"light warnings ({len(light_warnings)}): {shown}{more}")
        if parser_warnings:
            shown = "; ".join(parser_warnings[:4])
            more = (f" and {len(parser_warnings) - 4} more"
                    if len(parser_warnings) > 4 else "")
            lines.append(
                f"parser warnings ({total_parser_warnings}): {shown}{more}")
        if emitter_files:
            lines.append(
                "no geometry, emitter markers only "
                f"({len(emitter_files)}): " + "; ".join(emitter_files)
                + " (particle effects are not imported)")
        if emitter_xp2b_files:
            lines.append(
                "no geometry, emitters (Particle Emitter, exports via "
                "XPlane2Blender) "
                f"({len(emitter_xp2b_files)}): "
                + "; ".join(emitter_xp2b_files))
        if acf_lights:
            lines.append(
                f"{len(acf_lights)} _lite light(s) imported as reference-only "
                "Blender lights in the 'ACF Lights' collection (not exported "
                "with any OBJ)")
        elif acf.lights and not mesh_only:
            lines.append(
                f"{len(acf.lights)} _lite light(s) found but none imported")
        if skipped_wreckage:
            lines.append(f"{skipped_wreckage} wreckage object(s) skipped")
        if prefill_count:
            lines.append(
                f"{prefill_count} prefill object(s) in the 'Prefill' "
                "collection (shown as wireframe so the cockpit stays "
                "visible; exported normally)")
        if hide_dataref_count:
            lines.append(
                f"{hide_dataref_count} object(s) carry an _obj_hide_dataref "
                "(recorded on the OBJ collection; imported visible)")
        lines.append(
            "placement on: offsets applied to mesh roots" if mesh_only and self.place_by_acf_offsets else
            "placement on: offsets applied to the header Empties "
            "(display only; the placement offset is subtracted before "
            "export, so placed and cleared exports are identical)"
            if self.place_by_acf_offsets else
            "placement off: objects at their OBJ origins")
        if rotation_warn:
            lines.append(
                "rotation offset(s) applied but unverified "
                "(no test aircraft has a non-zero rotation offset)")
        ignored = []
        for section, count in sorted(acf.section_counts.items()):
            # 0.8.1: _lite is imported as reference-only lights, not ignored.
            if section == "_lite":
                continue
            ignored.append(section)
        if acf.has_panel_3d:
            ignored.append("PANEL_3D")
        if acf.has_panel_2d:
            ignored.append("PANEL_2D")
        # 0.13.0: _vrconfig.txt is read, not ignored (DESIGN-vrconfig.md
        if vrconfig_info is not None and vrconfig_info.get("unreadable"):
            ignored.append("vrconfig (unreadable)")
        lines.extend(_vrconfig_report_lines(vrconfig_info))
        # 0.14.0: export compatibility is automatic — one notice line
        # per import, with the detected XP2B version when present.
        compat_level, compat_notice = _export_compat_notice()
        lines.append(compat_notice)
        lines.append(
            "ignored (no OBJ equivalent): " + ", ".join(ignored)
            if ignored else "ignored (no OBJ equivalent): nothing")

        summary = "\n".join(lines)
        print("[X-Plane .acf import]\n" + summary)
        if acf.warnings:
            for warning in acf.warnings:
                print("[X-Plane .acf import][warning] " + warning)
        if acf.missing or failed or compat_level == "WARNING":
            self.report({"WARNING"}, " | ".join(lines))
        else:
            self.report({"INFO"}, " | ".join(lines[:1]))
        return {"FINISHED"}


def _menu_func_import(self, context):
    self.layout.operator(IMPORT_SCENE_OT_xplane_obj.bl_idname, text="X-Plane OBJ (.obj)")
    self.layout.operator(IMPORT_SCENE_OT_xplane_acf.bl_idname, text="X-Plane Aircraft (.acf)")


class IMPORT_SCENE_OT_xplane_package_particles(Operator, ImportHelper):
    """Copy a re-exported OBJ's particle files next to it (0.11.0, B5).

    XPlane2Blender writes only the ``PARTICLE_SYSTEM`` filename into the
    exported OBJ — it never copies the ``.pss`` file or its texture, so
    a re-exported ``particles.obj`` is silent in the sim until those
    files sit next to it.  Run this operator AFTER re-exporting with
    XPlane2Blender: it reads the ``PARTICLE_SYSTEM`` line from the
    exported OBJ, finds the source ``.pss`` from the absolute path the
    importer stored on the root object
    (``xplane_particle_system_source``), and copies the ``.pss`` plus
    every texture named by a ``TEXTURE`` line in the ``.pss`` (resolved
    relative to the source ``.pss`` directory; a same-stem ``.png`` is
    the fallback when the ``.pss`` has no ``TEXTURE`` line) next to the
    exported OBJ.  The ``.pss`` contents are never parsed (no published
    grammar).  Missing files warn, never fail: the operator reports
    copied vs missing and always finishes.
    """

    bl_idname = "import_scene.xplane_package_particles"
    bl_label = "Package X-Plane Particle Files (.pss/.png)"
    bl_options = {"INTERNAL", "UNDO"}

    filename_ext = ".obj"
    filter_glob: StringProperty(default="*.obj", options={"HIDDEN"})

    def invoke(self, context, event):
        # Default the file selector to the .blend directory (the
        # exported OBJ usually sits next to the .blend or in an export
        # folder under it).
        if not self.filepath:
            try:
                blend_dir = os.path.dirname(bpy.path.abspath("//"))
                if blend_dir:
                    self.filepath = blend_dir + os.sep
            except Exception:
                pass
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        exported = os.path.abspath(self.filepath)
        try:
            with open(exported, "r", encoding="utf-8", errors="replace") as handle:
                exported_lines = handle.readlines()
        except OSError as exc:
            self.report({"ERROR"}, f"Cannot read exported OBJ '{exported}': {exc}")
            return {"CANCELLED"}
        pss_name = ""
        for line in exported_lines:
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "PARTICLE_SYSTEM":
                pss_name = parts[1].strip().strip('"')
                break
        if not pss_name:
            self.report({"INFO"},
                        "No PARTICLE_SYSTEM line in the exported OBJ — "
                        "nothing to package")
            return {"FINISHED"}
        dest_dir = os.path.dirname(exported)
        # Source .pss: the absolute path the importer stored on the
        # root object at import time.  Prefer the active object, then
        # any object whose stored basename matches the exported name.
        stored = []
        for obj in bpy.data.objects:
            try:
                value = obj.get("xplane_particle_system_source", "")
            except Exception:
                value = ""
            if value:
                stored.append((obj, str(value)))
        source_pss = ""
        if stored:
            active = context.active_object
            for obj, value in stored:
                if obj is active and os.path.basename(value) == pss_name:
                    source_pss = value
                    break
            if not source_pss:
                for _obj, value in stored:
                    if os.path.basename(value) == pss_name:
                        source_pss = value
                        break
            if not source_pss:
                source_pss = stored[0][1]
        copied = []
        missing = []
        if not source_pss or not os.path.isfile(source_pss):
            missing.append(
                f"particle system '{pss_name}' not found"
                + (f" at {source_pss}" if source_pss else
                   " — import the OBJ with the X-Plane OBJ Importer "
                   "first (it records the source .pss path on the root "
                   "object)")
                + " — the re-exported OBJ references it but the file "
                "was not copied")
        else:
            source_dir = os.path.dirname(os.path.abspath(source_pss))
            # The copy set: the .pss plus every texture named by a
            # TEXTURE line in the .pss (resolved relative to the source
            # .pss directory).
            textures = []
            try:
                with open(source_pss, "r", encoding="utf-8",
                          errors="replace") as handle:
                    for line in handle:
                        parts = line.split()
                        if len(parts) >= 2 and parts[0] == "TEXTURE":
                            textures.append(parts[1].strip().strip('"'))
            except OSError:
                textures = []
            if not textures:
                stem = os.path.splitext(os.path.basename(source_pss))[0]
                textures = [stem + ".png"]
            files_to_copy = [(source_pss, pss_name)]
            for tex in textures:
                files_to_copy.append(
                    (os.path.join(source_dir, tex), tex))
            for src, name in files_to_copy:
                dest = os.path.join(dest_dir, os.path.basename(name))
                if os.path.isfile(src):
                    try:
                        shutil.copyfile(src, dest)
                        copied.append(os.path.basename(name))
                    except OSError as exc:
                        missing.append(
                            f"particle file '{name}' could not be copied "
                            f"({exc})")
                else:
                    missing.append(
                        f"particle texture {name} not found at {src} — "
                        "the re-exported OBJ references it but the file "
                        "was not copied")
        lines = []
        if copied:
            lines.append(
                "packaged particle files: " + ", ".join(copied)
                + f" → {dest_dir}")
        for item in missing:
            lines.append("WARNING: " + item)
        summary = "\n".join(lines) if lines else "nothing packaged"
        print("[X-Plane package particles]\n" + summary)
        if missing:
            self.report({"WARNING"}, " | ".join(lines))
        else:
            self.report({"INFO"}, " | ".join(lines))
        return {"FINISHED"}


class IMPORT_SCENE_OT_xplane_package_decals(Operator, ImportHelper):
    """Copy a re-exported OBJ's decal files next to it (0.12.0, B4).

    XPlane2Blender writes only the ``DECAL_LIB`` filename into the
    exported OBJ — it never copies the ``.dcl`` file, so a re-exported
    OBJ shows no decals in the sim until the library sits next to it.
    Run this operator AFTER re-exporting with XPlane2Blender: it reads
    the ``DECAL_LIB`` lines from the exported OBJ, finds the source
    ``.dcl`` from the path the importer stored on the root object
    (``xplane_decal_lib_source`` / ``_2``, resolved against the source
    OBJ's folder recorded in ``xplane_source``), and copies each
    ``.dcl`` byte-identical next to the exported OBJ.  The ``.dcl``
    contents are NEVER parsed.  Missing files warn, never fail: the
    operator reports copied vs missing and always finishes.
    """

    bl_idname = "import_scene.xplane_package_decals"
    bl_label = "Package X-Plane Decal Files (.dcl)"
    bl_options = {"INTERNAL", "UNDO"}

    filename_ext = ".obj"
    filter_glob: StringProperty(default="*.obj", options={"HIDDEN"})

    def invoke(self, context, event):
        if not self.filepath:
            try:
                blend_dir = os.path.dirname(bpy.path.abspath("//"))
                if blend_dir:
                    self.filepath = blend_dir + os.sep
            except Exception:
                pass
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        exported = os.path.abspath(self.filepath)
        try:
            with open(exported, "r", encoding="utf-8", errors="replace") as handle:
                exported_lines = handle.readlines()
        except OSError as exc:
            self.report({"ERROR"}, f"Cannot read exported OBJ '{exported}': {exc}")
            return {"CANCELLED"}
        dcl_names = []
        for line in exported_lines:
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "DECAL_LIB":
                name = parts[1].strip().strip('"')
                if name not in dcl_names:
                    dcl_names.append(name)
        if not dcl_names:
            self.report({"INFO"},
                        "No DECAL_LIB line in the exported OBJ — "
                        "nothing to package")
            return {"FINISHED"}
        dest_dir = os.path.dirname(exported)
        # Source .dcl: the path the importer stored on the root object
        # at import time (relative to the source OBJ's folder).
        stored = {}
        source_dir = ""
        for obj in bpy.data.objects:
            try:
                src = obj.get("xplane_source", "")
            except Exception:
                src = ""
            if src:
                source_dir = os.path.dirname(os.path.abspath(str(src)))
            for key in ("xplane_decal_lib_source",
                        "xplane_decal_lib_source_2"):
                try:
                    value = obj.get(key, "")
                except Exception:
                    value = ""
                if value:
                    stored[str(value)] = obj
        copied = []
        missing = []
        for name in dcl_names:
            source = ""
            if name in stored:
                candidate = os.path.join(source_dir, name)
                if os.path.isfile(candidate):
                    source = candidate
            if not source:
                # Fall back to a source path stored verbatim.
                for value in stored:
                    if os.path.basename(value) == name and os.path.isfile(value):
                        source = value
                        break
            if not source:
                missing.append(
                    f"decal library '{name}' not found"
                    + (" — import the OBJ with the X-Plane OBJ Importer "
                       "first (it records the source .dcl path on the root "
                       "object)" if not stored else "")
                    + " — the re-exported OBJ references it but the file "
                    "was not copied")
                continue
            dest = os.path.join(dest_dir, os.path.basename(name))
            try:
                shutil.copyfile(source, dest)
                copied.append(os.path.basename(name))
            except OSError as exc:
                missing.append(
                    f"decal library '{name}' could not be copied ({exc})")
        lines = []
        if copied:
            lines.append(
                "packaged decal files: " + ", ".join(copied)
                + f" -> {dest_dir}")
        for item in missing:
            lines.append("WARNING: " + item)
        summary = "\n".join(lines) if lines else "nothing packaged"
        print("[X-Plane package decals]\n" + summary)
        if missing:
            self.report({"WARNING"}, " | ".join(lines))
        else:
            self.report({"INFO"}, " | ".join(lines))
        return {"FINISHED"}


# 0.9.0: the standalone "Clear X-Plane .acf Placement" operator is gone
# from the UI (it only polluted the menu — clearing is optional and the
# placement is a checkbox in the .acf import dialog now).  The work
# itself stays as the internal/script function :func:`_clear_acf_placement`
# above, with its tests; nothing else referenced the operator class.


classes = (IMPORT_SCENE_OT_xplane_obj, IMPORT_SCENE_OT_xplane_acf,
           IMPORT_SCENE_OT_xplane_package_particles,
           IMPORT_SCENE_OT_xplane_package_decals)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(_menu_func_import)
    # 0.12.0 (B2): the bundled XP2B patch must be live at EXPORT time
    # — apply it at registration too (idempotent; a missing patch or
    # an XP2B whose hook points do not match leaves the original
    # behaviour in place).
    _ensure_xp2b_patch()


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu_func_import)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
