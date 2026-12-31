"""Compare light parameters in aircraft coordinates at several gear poses."""
from mathutils import Matrix, Vector
from math import radians
from xplane_obj_importer.blender_import import _load_light_param_defs
from xplane_obj_importer.parser import _keys_value_at

DEFS = _load_light_param_defs()


def effective_params(model, light, tokens, gear=None):
    columns = DEFS.get(light.name, ())
    if light.kind != "param" or not all(c in columns for c in ("DX", "DY", "DZ")):
        return tuple(tokens)
    indices = [columns.index(c) for c in ("DX", "DY", "DZ")]
    if len(tokens) <= max(indices):
        return tuple(tokens)
    direction = Vector(tuple(float(tokens[i]) for i in indices))
    index = light.node
    while index is not None:
        node = model.anim_nodes[index]
        if node.kind == "static" and node.static_matrix:
            m = node.static_matrix
            direction = Matrix((m[:3], m[4:7], m[8:11])) @ direction
        elif node.kind == "keyed_rot" and gear is not None:
            angle = node.rest_scalar
            if node.dataref == "sim/flightmodel2/gear/deploy_ratio[0]":
                angle = _keys_value_at(node.keys, gear)[0]
            direction = Matrix.Rotation(radians(angle), 3, Vector(node.axis)) @ direction
        index = node.parent
    values = list(tokens)
    for i, value in zip(indices, direction):
        values[i] = round(value, 4)
    return tuple(values)
