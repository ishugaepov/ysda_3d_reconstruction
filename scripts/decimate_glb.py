"""Decimate a vertex-coloured GLB to a target face count, carrying colours by nearest original vertex.

  ~/src/uniforge3d-venv/bin/python scripts/decimate_glb.py in.glb out.glb 300000

The input is read straight from the GLB buffers: our GLBs (ComfyUI's writer) store COLOR_0 as float VEC3, which
trimesh's loader didn't pick up, so earlier decimated models silently lost their colours (journal 0020).
"""
import json
import struct
import sys

import fast_simplification
import numpy as np
import trimesh
from scipy.spatial import cKDTree

_DTYPES = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
_SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path):
    """POSITION, faces and COLOR_0 (float RGB in [0, 1], or None) of the first primitive of a GLB."""
    data = open(path, "rb").read()
    magic, _, _ = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF", f"{path}: not a GLB"
    chunks, off = [], 12
    while off < len(data):
        clen, _ = struct.unpack_from("<II", data, off)
        chunks.append(data[off + 8:off + 8 + clen])
        off += 8 + clen
    js, blob = json.loads(chunks[0]), chunks[1]
    assert all("matrix" not in n and "rotation" not in n and "scale" not in n and "translation" not in n
               for n in js.get("nodes", [])), "node transforms are not supported"

    def accessor(i):
        a = js["accessors"][i]
        bv = js["bufferViews"][a["bufferView"]]
        dt, n = _DTYPES[a["componentType"]], _SIZES[a["type"]]
        assert bv.get("byteStride", np.dtype(dt).itemsize * n) == np.dtype(dt).itemsize * n, "strided buffers"
        arr = np.frombuffer(blob, dt, a["count"] * n, bv.get("byteOffset", 0) + a.get("byteOffset", 0))
        arr = arr.reshape(a["count"], n)
        return arr.astype(np.float32) / np.iinfo(dt).max if a.get("normalized") else arr

    prim = js["meshes"][0]["primitives"][0]
    v = accessor(prim["attributes"]["POSITION"]).astype(np.float32)
    f = accessor(prim["indices"]).reshape(-1, 3).astype(np.int64)
    c = accessor(prim["attributes"]["COLOR_0"])[:, :3].astype(np.float32) if "COLOR_0" in prim["attributes"] else None
    return v, f, c


if __name__ == "__main__":
    src, dst, target = sys.argv[1], sys.argv[2], int(sys.argv[3])
    v, f, cols = read_glb(src)
    m = trimesh.Trimesh(v, f, process=False)
    n0 = len(m.vertices)
    m.merge_vertices()            # exported meshes can duplicate vertices per face, which blocks edge collapses
    print(f"merged vertices: {n0} -> {len(m.vertices)}; colours: {'yes' if cols is not None else 'none'}")
    v1, f1 = np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32)
    v2, f2 = v1, f1
    for agg in (7, 10, 14):        # dual-grid meshes have non-manifold bits; raise aggressiveness until on target
        if len(f2) <= target * 1.05:
            break
        v2, f2 = fast_simplification.simplify(v2, f2, target_reduction=1.0 - target / len(f2), agg=agg)
        print(f"  agg {agg}: {len(f2)} faces")
    out = trimesh.Trimesh(v2, f2, process=False)
    if cols is not None:
        _, idx = cKDTree(v).query(v2)
        rgba = np.concatenate([np.clip(cols[idx] * 255 + 0.5, 0, 255), np.full((len(v2), 1), 255)], 1).astype(np.uint8)
        out.visual = trimesh.visual.ColorVisuals(out, vertex_colors=rgba)
    out.export(dst)
    _, _, back = read_glb(dst)
    print(f"{src}: {len(f)} -> {len(f2)} faces -> {dst}; colours written: {back is not None}")
