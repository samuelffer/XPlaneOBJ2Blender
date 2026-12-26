"""Read an MCX-exported COLLADA (.dae) and return world-space triangles.

Used only as a black-box test oracle: ModelConverterX imports an X-Plane OBJ8
and exports DAE, then this script compares the resulting geometry with what our
parser produces.  No MCX code or assets are part of the add-on.
"""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

import numpy as np


def load_dae_world(path: str, convert_y_up: bool = False):
    """Return world-space corners in Blender coordinates.

    MCX's COLLADA writer embeds the X-Plane->Z-up axis conversion in the root
    node matrix while also declaring Y_UP, and Blender's Collada importer does
    not apply a second axis conversion when that root matrix is present.  The
    default here mirrors what Blender actually shows after importing the DAE.
    """
    root = ET.parse(path).getroot()
    ns = {"c": root.tag.split("}")[0][1:]}
    geoms = {}
    for g in root.findall(".//c:library_geometries/c:geometry", ns):
        mesh = g.find("c:mesh", ns)
        src = {}
        for s in mesh.findall("c:source", ns):
            fa = s.find("c:float_array", ns)
            acc = s.find("c:technique_common/c:accessor", ns)
            arr = np.array([float(x) for x in fa.text.split()], dtype=float)
            stride = int(acc.attrib.get("stride", "1"))
            src[s.attrib["id"]] = arr.reshape(-1, stride)

        # vertices id -> {semantic: source id}
        verts = {}
        for v in mesh.findall("c:vertices", ns):
            sem = {}
            for inp in v.findall("c:input", ns):
                sem[inp.attrib["semantic"]] = inp.attrib["source"][1:]
            verts[v.attrib["id"]] = sem

        prims = []
        for prim in list(mesh.findall("c:polylist", ns)) + list(mesh.findall("c:triangles", ns)):
            inputs = prim.findall("c:input", ns)
            stride = max(int(i.attrib["offset"]) for i in inputs) + 1
            by_sem = {i.attrib["semantic"]: i for i in inputs}
            # A primitive usually references the <vertices> element with
            # semantic="VERTEX"; the position source lives inside it.
            pos_inp = by_sem.get("POSITION") or by_sem["VERTEX"]
            nor_inp = by_sem.get("NORMAL")
            pos_src = (verts[pos_inp.attrib["source"][1:]].get("POSITION")
                       if pos_inp.attrib["source"].startswith("#")
                       and pos_inp.attrib["source"][1:] in verts
                       else pos_inp.attrib["source"][1:])
            nor_src = None
            if nor_inp is not None:
                nor_src = (verts[nor_inp.attrib["source"][1:]].get("NORMAL")
                           if nor_inp.attrib["source"].startswith("#")
                           and nor_inp.attrib["source"][1:] in verts
                           else nor_inp.attrib["source"][1:])
            p = prim.find("c:p", ns)
            if p is None:
                continue
            vals = [int(x) for x in p.text.split()]
            vc = prim.find("c:vcount", ns)
            counts = [int(x) for x in vc.text.split()] if vc is not None else [3] * (len(vals) // (3 * stride))
            tris = []
            vi = 0
            for count in counts:
                corners = [vals[vi + k * stride: vi + (k + 1) * stride] for k in range(count)]
                vi += count * stride
                for k in range(1, count - 1):
                    tris.append((corners[0], corners[k], corners[k + 1]))
            prims.append({
                "pos_src": pos_src, "nor_src": nor_src, "tris": tris,
                "pos_off": int(pos_inp.attrib["offset"]),
                "nor_off": int(nor_inp.attrib["offset"]) if nor_inp is not None else 0,
            })
        geoms[g.attrib["id"]] = (src, prims)

    out_pos = []
    out_nor = []
    out_tris = 0

    def mat_from_text(txt):
        v = [float(x) for x in txt.split()]
        return np.array(v, dtype=float).reshape((4, 4), order="F")

    def walk(node, parent):
        nonlocal out_tris
        m = parent.copy()
        mt = node.find("c:matrix", ns)
        if mt is not None:
            m = m @ mat_from_text(mt.text)
        ig = node.find("c:instance_geometry", ns)
        if ig is not None:
            gid = ig.attrib["url"][1:]
            src, prims = geoms[gid]
            for prim in prims:
                P = src[prim["pos_src"]]
                N = src[prim["nor_src"]] if prim["nor_src"] else None
                for tri in prim["tris"]:
                    for c in tri:
                        p = P[c[prim["pos_off"]]]
                        hp = np.array([p[0], p[1], p[2], 1.0])
                        wp = (m @ hp)[:3]
                        if convert_y_up:
                            wp = np.array([wp[0], -wp[2], wp[1]])
                        out_pos.append((wp[0], wp[1], wp[2]))
                        if N is not None:
                            nn = m[:3, :3] @ N[c[prim["nor_off"]]]
                            ln = np.linalg.norm(nn)
                            if ln > 0:
                                nn = nn / ln
                            if convert_y_up:
                                nn = np.array([nn[0], -nn[2], nn[1]])
                            out_nor.append((nn[0], nn[1], nn[2]))
                out_tris += len(prim["tris"])
        for ch in node.findall("c:node", ns):
            walk(ch, m)

    for n in root.findall(".//c:library_visual_scenes/c:visual_scene/c:node", ns):
        walk(n, np.eye(4))
    return np.array(out_pos, dtype=float).reshape(-1, 3) if out_pos else np.zeros((0, 3)), out_tris, (
        np.array(out_nor, dtype=float).reshape(-1, 3) if out_nor else np.zeros((0, 3))
    )


if __name__ == "__main__":
    path = sys.argv[1]
    pos, ntri, nor = load_dae_world(path)
    print("triangles", ntri, "corners", len(pos))
    if len(pos):
        print("bounds", np.round(pos.min(0), 4), np.round(pos.max(0), 4))
