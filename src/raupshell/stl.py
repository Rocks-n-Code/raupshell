"""STL export (binary or ASCII) with no dependencies beyond numpy."""

import io

import numpy as np

_RECORD = np.dtype([
    ("normal", "<f4", 3),
    ("v", "<f4", (3, 3)),
    ("attr", "<u2"),
])


def stl_bytes(mesh, name="raupshell", binary=True):
    """Encode a mesh as STL. Units are whatever the mesh is in (use
    ``Mesh.scaled`` to set millimetres for printing)."""
    if binary:
        records = np.zeros(len(mesh.faces), dtype=_RECORD)
        records["normal"] = mesh.face_normals
        records["v"] = mesh.vertices[mesh.faces]
        header = name.encode("ascii", "replace")[:80].ljust(80, b" ")
        return header + np.uint32(len(records)).tobytes() + records.tobytes()

    out = io.StringIO()
    out.write(f"solid {name}\n")
    for n, tri in zip(mesh.face_normals, mesh.vertices[mesh.faces]):
        out.write(f"  facet normal {n[0]:e} {n[1]:e} {n[2]:e}\n    outer loop\n")
        for v in tri:
            out.write(f"      vertex {v[0]:e} {v[1]:e} {v[2]:e}\n")
        out.write("    endloop\n  endfacet\n")
    out.write(f"endsolid {name}\n")
    return out.getvalue().encode("ascii")


def write_stl(mesh, path, name="raupshell", binary=True):
    with open(path, "wb") as f:
        f.write(stl_bytes(mesh, name=name, binary=binary))
