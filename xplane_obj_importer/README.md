# X-Plane OBJ Importer (OBJ8) for Blender

![Blender](https://img.shields.io/badge/Blender-3.6–4.5-orange)
![License](https://img.shields.io/badge/license-GPL--3.0-green)

Import X-Plane aircraft and individual OBJ8 models directly into Blender for repainting, mesh editing, animation preview and re-export.

## Features

- Import individual OBJ8 files or assemble aircraft from ACF files.
- Load materials, textures, UVs and custom normals.
- Preserve animation rigs and datarefs using Automatic Configuration.
- Import editable static geometry with Static Model.
- Preview animations using the Dataref Animation Controller (Beta).
- Integrate with XPlane2Blender for re-export, including supported manipulators and VR configuration.

## Installation

Download the appropriate ZIP from [Releases](https://github.com/samuelffer/XPlaneOBJ2Blender/releases).

| Blender | Package | Installation |
| --- | --- | --- |
| 3.6, 4.0, 4.1 | Legacy | Edit > Preferences > Add-ons > Install |
| 4.2–4.5 | Extension | Edit > Preferences > Get Extensions > Install from Disk |

Select the ZIP without extracting it and enable **X-Plane OBJ Importer (OBJ8)**.

## Usage

1. Preserve the aircraft directory structure so referenced textures can be found.
2. Choose **File > Import > X-Plane OBJ (.obj)** or **X-Plane Aircraft (.acf)**.
3. Keep **Automatic Configuration** enabled for animations and re-export. For repainting or mesh editing, disable it and enable **Static Model**.
4. To preview animations, press **N** in the 3D viewport, open the **X-Plane** tab and expand a dataref group. Use **Reset to Timeline** to return to normal timeline control.

Static Model applies transforms to editable geometry and omits animation rigs. The resulting pose depends on the model.

For re-export, enable the compatible XPlane2Blender exporter before importing, preserve the rig and work on a copy of the aircraft. Check the result in the simulator. The importer can also operate independently.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE) and [CHANGELOG](CHANGELOG.md).
