"""Pure-Python comparison of two OBJ8 files (original vs re-export).

Same method as ~/workspace/xplane-0.9/proj/tests/test_roundtrip.py:
- parse both with our parser at poses None, 0.0, 0.5, 1.0
- symmetric max nearest-vertex distance via KDTree (scipy if present,
  else brute-force in chunks via numpy)
- triangle counts, keyed animation channel comparison (kind/dataref/loop/
  key inputs + outputs, keyed_trans outputs relative to rest, tol 0.001),
  visibility rules, manipulators, lights, light levels.

Usage: python3 compare_obj.py <orig.obj> <reexp.obj>
Prints JSON on stdout.
"""
import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "/home/hatch/workspace/xplane-0.12/work12")
from xplane_obj_importer.parser import parse_xplane_obj  # noqa: E402

try:
    from scipy.spatial import cKDTree as KDTree
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False


def max_nn(a, b):
    if len(a) == 0 and len(b) == 0:
        return 0.0
    if HAVE_SCIPY:
        d1, _ = KDTree(b).query(a, k=1)
        d2, _ = KDTree(a).query(b, k=1)
        return float(max(d1.max(initial=0.0), d2.max(initial=0.0)))
    # brute force in chunks
    def one(p, ref):
        m = 0.0
        for i in range(0, len(p), 2048):
            chunk = p[i:i + 2048]
            d = ((chunk[:, None, :] - ref[None, :, :]) ** 2).sum(-1)
            m = max(m, float(np.sqrt(d.min(axis=1)).max(initial=0.0)))
        return m
    return max(one(a, b), one(b, a))


def coords(path, pose):
    parsed = parse_xplane_obj(path, animation_value=pose)
    return np.asarray(parsed.positions, dtype=np.float64).reshape(-1, 3), parsed


def channels(model):
    def key_out(node, k):
        if node.kind == "keyed_trans":
            return tuple(v - r for v, r in zip(k[1], node.rest_translation))
        return tuple(k[1])
    return sorted(
        (n.kind, n.dataref, n.loop,
         tuple((k[0], key_out(n, k)) for k in n.keys))
        for n in model.anim_nodes if n.kind.startswith("keyed_"))


def channels_match(a, b, tol=0.001):
    b = list(b)
    unmatched = []
    for rec in a:
        found = None
        for i, other in enumerate(b):
            if rec[0] != other[0] or rec[1] != other[1]:
                continue
            if abs(rec[2] - other[2]) > 1e-5 or len(rec[3]) != len(other[3]):
                continue
            ok = True
            for (i1, o1), (i2, o2) in zip(rec[3], other[3]):
                if abs(i1 - i2) > 1e-5 or len(o1) != len(o2):
                    ok = False
                    break
                if any(abs(x - y) > tol for x, y in zip(o1, o2)):
                    ok = False
                    break
            if ok:
                found = i
                break
        if found is None:
            unmatched.append(rec)
        else:
            b.pop(found)
    return unmatched, b


def light_levels(model):
    # Same as test_roundtrip.py: distinct levels + triangles per level.
    def key(l):
        return (round(l.v1, 4), round(l.v2, 4), l.dataref,
                round(l.brightness, 4) if l.brightness is not None else None)
    distinct = {key(l) for l in model.light_levels}
    per_level = Counter()
    for tri_level in model.light_level_tri:
        if tri_level >= 0:
            per_level[key(model.light_levels[tri_level])] += 1
    return distinct, per_level


def manipulators(model):
    # Same normalisation as test_roundtrip.py.
    def norm(m):
        params = tuple(round(p, 4) if isinstance(p, float) else p for p in m.params)
        detent = None
        if m.type == "drag_axis":
            detent = (
                m.detented,
                tuple(round(c, 4) if isinstance(c, float) else c
                      for c in m.detent_axis) if m.detent_axis else None,
            )
        return (
            m.type, params, detent,
            tuple((round(s, 4), round(e, 4), round(h, 4))
                  for s, e, h in m.detent_ranges),
            round(m.wheel_delta, 4) if m.wheel_delta is not None else None,
            m.verbatim,
        )
    return Counter(norm(m) for m in model.manipulators)


def visibility(model):
    from collections import Counter
    return Counter(
        (rule.kind, round(rule.v1, 5), round(rule.v2, 5), rule.dataref, round(rule.loop, 5))
        for n in model.anim_nodes if n.kind == "visibility"
        for rule in n.visibility)


def main():
    orig, reexp = sys.argv[1], sys.argv[2]
    out = {"orig": orig, "reexp": reexp, "poses": {}}
    for pose in (None, 0.0, 0.5, 1.0):
        (a, pa), (b, pb) = coords(orig, pose), coords(reexp, pose)
        err = max_nn(a, b) if len(a) or len(b) else 0.0
        out["poses"][str(pose)] = {
            "orig_corners": len(a), "reexp_corners": len(b),
            "orig_tris": len(a) // 3, "reexp_tris": len(b) // 3,
            "max_nn_m": err,
            "orig_degenerate": pa.skipped_degenerate_triangles,
            "reexp_degenerate": pb.skipped_degenerate_triangles,
        }
    oa = parse_xplane_obj(orig, collect_animations=True)
    ob = parse_xplane_obj(reexp, collect_animations=True)
    ca, cb = channels(oa), channels(ob)
    um_a, um_b = channels_match(ca, cb)
    out["channels"] = {
        "orig": len(ca), "reexp": len(cb),
        "unmatched_orig": [[c[0], c[1], c[2], [[k[0], list(k[1])] for k in c[3]]] for c in um_a],
        "unmatched_reexp": [[c[0], c[1], c[2], [[k[0], list(k[1])] for k in c[3]]] for c in um_b],
    }
    va, vb = visibility(oa), visibility(ob)
    out["visibility"] = {"orig": sum(va.values()), "reexp": sum(vb.values()),
                         "diff_orig_minus_reexp": [[list(k), v] for k, v in (va - vb).items()],
                         "diff_reexp_minus_orig": [[list(k), v] for k, v in (vb - va).items()]}
    from collections import Counter
    ma, mb = manipulators(oa), manipulators(ob)
    out["manipulators"] = {"orig": sum(ma.values()), "reexp": sum(mb.values()),
                           "lost": [[list(k), v] for k, v in (ma - mb).items()],
                           "gained": [[list(k), v] for k, v in (mb - ma).items()]}
    out["lights"] = {"orig": len(oa.lights), "reexp": len(ob.lights)}
    lla, llb = light_levels(oa), light_levels(ob)
    out["light_levels"] = {
        "orig_distinct": len(lla[0]), "reexp_distinct": len(llb[0]),
        "orig_entries": len(oa.light_levels), "reexp_entries": len(ob.light_levels),
        "distinct_only_orig": len(lla[0] - llb[0]),
        "distinct_only_reexp": len(llb[0] - lla[0]),
        "tri_per_level_equal": dict(lla[1]) == dict(llb[1]),
    }
    out["orig_emitted_tris"] = oa.emitted_triangles
    out["reexp_emitted_tris"] = ob.emitted_triangles
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
