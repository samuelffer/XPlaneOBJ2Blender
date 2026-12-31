# X-Plane OBJ Importer changelog

See the [README](README.md) for installation and usage. Historical entries describe the behavior of each version.

## 1.0.0

- Corrected directional LIGHT_PARAM beams under static rotations, including animated nose gear and visibility groups. Verified the A330 landing lights and F-14D taxi light at three gear positions. Reimport original OBJs to refresh existing rigs.

- Added compatibility with Blender 3.6 through 4.5, with Legacy and Extension packages.
- Fixed silent animation failures in Blender 4.4 and 4.5 by explicitly creating and binding Action Slots.
- Enabled custom split normals on Blender 3.6 and 4.0.
- Adapted material mixing to the available shader node API.
- Centralized Blender API compatibility in compat.py.
- Verified the official XPlane2Blender 4.4.0-rc-1 exporter on Blender 3.6.23, 4.0.2, 4.1.1, 4.2.23, 4.3.2, 4.4.3 and 4.5.18.
- Ubuntu results per version included 220 parser tests, 87 integration tests, 115 roundtrip tests, 14 VR tests and three tests each for Static Model and Dataref Animation Controller.
- Independent Windows checks passed on the same seven versions, including 220 parser, 87 integration and 14 VR tests per version, complete F-14D imports, static RV-10 imports and selected re-export tests. The complete Linux roundtrip suite and simulator flight validation remain outside the Windows results.
- Blender 5.x and versions older than 3.6 are outside the validated compatibility range.

## 0.16.0

- Added Static Model for OBJ and ACF imports, preserving editable meshes, UVs, normals and materials while omitting animation rigs, wheel helpers, lights and VR references.
- Simplified manual import options and adapted the Dataref Controller header to narrow sidebars.
- Added static import and installation tests.

## 0.15.0

- Introduced the Dataref Animation Controller (Beta). Sliders preview imported animation curves by dataref path, and Reset to Timeline restores the current frame.
- Matching dataref paths share controls. Preview does not write keyframes.

## 0.14.3

- Excluded wreckage models from ACF imports.
- Kept unreferenced OBJ imports enabled by default. Weapons retain their OBJ origins.
- Organized import options into collapsible sections with English labels.
- Removed particle and decal packaging commands from the import menu.

## 0.14.2

- Preserved custom-light RGBA, MAGNET orientation and GLOBAL_specular during re-export.
- Improved ACF placement tests.

## 0.14.1

- Preserved photometric cd suffixes, displayed Prefill as wireframe and added optional unreferenced OBJ imports.

## 0.14.0

- Implemented PBR normal-map decoding, including NORMAL_METALNESS and TEXTURE_MAP channels.
- Added optional VR configuration imports for OBJ and ACF.
- Automatically enabled export compatibility when a compatible XPlane2Blender installation is detected.
- Added viewport colors for hidden geometry and camera collision meshes.
- Skipped malformed short light parameters with explicit warnings.
- Verified 215 parser tests, 87 integration tests and 114 roundtrip tests.

## 0.13.0

- Imported VR hotspots and manipulator overrides into separate collections.
- Fixed stale XPlane2Blender keyframe cache between successive exports.
- Read ACF center-of-gravity coordinates and prevented ACF placement offsets from being baked into exported OBJ files.
- Connected normal-map alpha to material specular.

## 0.12.2

- Replaced exact exporter-version guards with structural hook checks. Verified XPlane2Blender 4.4.0 and 4.5.0.

## 0.12.1

- Fixed missing export texture fields in object and collection layers.
- Preserved user-applied object-root translations and rotations in exported files.
- Verified 211 parser tests, 82 integration tests and 114 roundtrip tests.

## 0.12.0

- Added secondary LODs, VLINE/LINES, landing-gear attributes, decal references and additional X-Plane 12 attributes.
- Added separate normal, material gloss and gloss texture slots.
- Extended scenery particle support and roundtrip coverage.

## 0.11.0

- Preserved material, collision, shadow, polygon offset, draped, shading and cockpit-region attributes.
- Fixed unwanted light rotations and cockpit import with hidden geometry.
- Added particle file packaging and performance improvements.

## 0.10.0

- Preserved duplicate animation keys and detents, hidden cockpit manipulators, MAGNET and camera collision attributes.
- Expanded particle support and compatibility testing.

## 0.9.0

- Expanded OBJ8 import and XPlane2Blender roundtrip support.

## 0.8.1

- Added NumPy acceleration and more granular import progress.
- Validated six complete Laminar aircraft and ACF placement roundtrips.

## 0.8.0

- Expanded aircraft assembly and ACF import support.

## 0.7.0

- Preserved ANIM_hide/show, animation loops, cockpit manipulators, lights and light levels.
- Expanded roundtrip comparisons to include animation, geometry and OBJ attributes.

## 0.6.0

- Added native OBJ pose to rig imports, scaled animation controls to model size and improved rig validation and export fidelity.
- Improved material preview memory usage and triangle-count checks.

## 0.5.0

- Simplified rig import and integrated export configuration, materials and datarefs with XPlane2Blender.

## 0.3.1

- Evaluated keyframed transforms at dataref zero to correct movable surface placement across aircraft.
- Retained ground-pose handling for landing gear.

## 0.3.0

- Corrected material transparency in Blender 4.1 and 4.2+.
- Improved fuel-cap placement and landing-gear ground pose.

## 0.2.0

- Corrected constant keyframed transforms and command ordering.
- Supported abbreviated legacy animation commands.
