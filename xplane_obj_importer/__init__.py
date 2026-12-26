bl_info = {
    "name": "X-Plane OBJ Importer (OBJ8)",
    "author": "X-Plane OBJ Importer contributors",
    "version": (0, 12, 2),
    "blender": (4, 1, 0),
    "location": "File > Import > X-Plane OBJ (.obj)",
    "description": "Import X-Plane OBJ8 models with textures, UVs, native-pose parts and a beta animation rig",
    "category": "Import-Export",
    "doc_url": "",
    "tracker_url": "",
}

def register():
    # Imported lazily so the pure-Python parser can be tested without Blender.
    from . import blender_import
    blender_import.register()


def unregister():
    from . import blender_import
    blender_import.unregister()
