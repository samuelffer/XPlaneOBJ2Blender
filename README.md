# X-Plane OBJ Importer (OBJ8) for Blender

![Version](https://img.shields.io/badge/version-0.12.2-blue)
![Blender](https://img.shields.io/badge/Blender-4.1-orange)
![License](https://img.shields.io/badge/license-GPL--3.0-green)
![X-Plane](https://img.shields.io/badge/X--Plane-11%20%7C%2012-lightgrey)

A Blender add-on for importing X-Plane aircraft and scenery `.obj` files directly into Blender (OBJ8 format, not Wavefront OBJ), without ModelConverterX and without an intermediate conversion.

The importer opens the X-Plane `.obj`, selects the main LOD, places the animated parts in the parked-aircraft static pose (gear down, gear doors open, shock absorbers compressed, covers and surfaces in place) and builds the mesh with UVs, custom normals and Principled BSDF materials with the textures already connected. Optionally (**beta**), it keeps the animated parts as a hierarchy of empties with Actions to preview each dataref's range in Blender.

- Version **0.12.2** for Blender 4.1
- License: **GPL-3.0-or-later** (see `LICENSE`)
- No ModelConverterX code or binary is used, copied or redistributed. MCX was only used as an external comparison reference during testing (scale, coordinates and the modelled pose of static parts match its conversion).

The version history (release notes) is in `CHANGELOG.md`, in the repository.

## Requirements

- Blender 4.1, tested on 4.1.1.
- **X-Plane OBJ8** files (header `I`/`A`, version, `OBJ`). Files made for X-Plane 11 and 12 are the focus; OBJ8 from X-Plane 9/10 works when it uses compatible commands.
- The referenced textures (`TEXTURE`, `TEXTURE_LIT`, `TEXTURE_NORMAL`/`TEXTURE_MAP`) must be in the same relative paths the aircraft uses.

## Installation

### Blender 4.1 (legacy package)

File: `Zips/xplane-obj-importer-0.12.2-blender41-legacy.zip`

1. Open `Edit > Preferences > Add-ons`.
2. Click `Install...` (or `Install from Disk...`) and select the ZIP.
3. Enable **X-Plane OBJ Importer (OBJ8)**.

The ZIP contains a single `xplane_obj_importer/` folder; no need to unpack it manually.

## Usage

1. `File > Import > X-Plane OBJ (.obj)` for a single OBJ, or `File > Import > X-Plane Aircraft (.acf)` for the whole aircraft (all OBJs from the `.acf`, each in its own collection).
2. Pick the X-Plane `.obj` or `.acf` (for example `Aircraft\Laminar Research\Cessna 172SP\objects\fuselage.obj`).
3. Adjust the options in the import dialog. The main ones: **Automatic identification** (detects rig mode, the cockpit layer and the pose on its own), **Import Animations as Rig** (creates the animated controls; frame 0 is the OBJ's native pose and frames 1–100 sweep each dataref), **Export Compatibility with XPlane2Blender** (prepares the export; enable it together with the rig to preserve the animations), **Materials & Textures** (creates materials and loads the textures) and **Include Hidden Geometry** (includes triangles under `ATTR_draw_disable`). For `.acf`, **Place objects by .acf offsets** applies each slot's offset — display only, it does not affect the export.

The object is created **at the origin** `(0, 0, 0)`, without recentering, at `1:1` scale in metres. The import summary (triangles, LODs, hidden geometry, missing textures, unknown commands) appears in the console and in Blender's report.

## What is imported

- **Mesh:** triangles from `VT`/`IDX`/`IDX10`/`TRIS`, with per-corner (loop) UVs and normals. X-Plane coordinates `(x, y, z)` → Blender `(x, -z, y)`, in metres.
- **LOD:** up to 4 LODs per file, with their ranges (`ATTR_LOD`).
- **Animations:** `ANIM_trans`/`ANIM_rotate` keyframed blocks become animated controls (beta rig) or a static pose, depending on the option; `ANIM_hide`/`ANIM_show` and `ANIM_keyframe_loop` are preserved.
- **Manipulators:** `ATTR_manip_*` (all 23 types) on the meshes; files with manipulators export as the `cockpit` layer.
- **Lights:** `LIGHT_PARAM`/`LIGHT_NAMED`/`LIGHT_CUSTOM`/`LIGHT_SPILL_CUSTOM` become Blender LIGHT objects; `ATTR_light_level` is preserved per batch.
- **Particles:** `EMITTER` + `PARTICLE_SYSTEM` become native emitters (the `.pss` + `.png` need to sit next to the re-exported `.obj` — there is a packaging operator under `File > Import`).
- **Textures and materials:** `TEXTURE`, `TEXTURE_LIT`, `TEXTURE_NORMAL`/`TEXTURE_MAP`, with the material attributes (`ATTR_hard`, `ATTR_poly_os`, `ATTR_shadow`, `ATTR_draped`, `ATTR_shade_flat/smooth`, `COCKPIT_REGION` and others).
- **X-Plane 12:** `ATTR_hud_glass`, rain/heat/wiper, `GLOBAL_luminance`, `TEXTURE_MAP` with 3 slots, `LOAD_CENTER`, `ATTR_landing_gear` and `DECAL_LIB` (referenced; the `.dcl` contents are not read).
- **Whole aircraft:** `.acf` mode imports every OBJ from the `.acf`, each in its own collection, with wreckage/prefill separated and `_lite` lights as reference.

## Known limitations

- The contents of `.pss` (particles) and `.dcl` (decals) files are never read — they are referenced and packaged byte-for-byte, and need to sit next to the re-exported `.obj`.
- `LIGHT_SPILL_CUSTOM` alpha does not roundtrip (Blender only has RGB); it is folded into the colour, which is visually exact for additive lights.
- The rig only animates rigid-body transforms per dataref (rotation and translation); there is no skeletal animation and no simulator logic.
- `.acf` mode imports the aircraft's OBJs; the `.acf`'s parametric parts (wings, gear, engines, propellers, doors, `PANEL_3D`/`PANEL_2D`) are not imported.

**User responsibility:** you are responsible for the aircraft you edit — including payware aircraft. The importer does not check licenses or block editing any file; respect the terms of the aircraft you are editing.

## Project structure

```
xplane_obj_importer/       add-on
  __init__.py              bl_info and registration
  parser.py                pure-Python OBJ8 parser (no bpy)
  blender_import.py        operator, mesh, materials, textures and animation rig
  xplane_patch_xp2b.py     in-memory XPlane2Blender patch (lines and root position)
  blender_manifest.toml    extension manifest for Blender 4.2+
tests/                     tests (parser 211, Blender integration 82, roundtrip 114)
tools/
  build_zips.py            builds and verifies the ZIPs in Zips/
  verify_delivery.py       opens the final ZIPs, installs and tests them in clean profiles
Zips/                      ready-to-install packages
```

## Build and test

```powershell
python tools/build_zips.py --legacy-only
python -m unittest discover -s tests -p test_parser.py
blender -b --factory-startup --python-exit-code 1 -P tests/test_blender_import.py
blender -b --factory-startup --python-exit-code 1 -P tests/test_roundtrip.py -- "D:/Documentos/XPlane2Blender-master" "path/gear.obj"
```
