bl_info = {
    "name": "X-Plane OBJ Importer (OBJ8)",
    "author": "X-Plane OBJ Importer contributors",
    "version": (1, 0, 0),
    "blender": (3, 6, 0),
    "location": "File > Import > X-Plane OBJ (.obj)",
    "description": "Import X-Plane OBJ8 models with textures, UVs, native-pose parts and a beta animation rig",
    "category": "Import-Export",
    "doc_url": "",
    "tracker_url": "",
}

def register():
    # Imported lazily so the pure-Python parser can be tested without Blender.
    from . import blender_import
    from . import controller
    blender_import.register()
    controller.register()


def unregister():
    from . import blender_import
    from . import controller
    controller.unregister()
    blender_import.unregister()
