# raupshell

Generate 3D shells from David Raup's (1966) morphospace of coiled shells and export them as STL for 3D printing.

Raup showed that most coiled shells (ammonites, nautiloids, snails, clams, brachiopods) can be described as a generating curve (the aperture) that spins around an axis while growing and sliding along it. Four numbers set the form:

| Parameter | Meaning | Range |
|---|---|---|
| **W** | Whorl expansion rate: how much the aperture grows per revolution | > 1 (≈1.2 for screw shells, ≈1000+ for clams) |
| **D** | Distance from the coiling axis: inner margin ÷ outer margin | 0 ≤ D < 1 (0 = no umbilicus) |
| **T** | Translation rate: movement along the axis per unit of movement away from it | ≥ 0 (0 = flat coil) |
| **S** | Aperture shape: height ÷ width of the elliptical generating curve | > 0 (1 = circle) |

## Install

```
pip install -e .            # from this folder
pip install -e .[test]      # with pytest
```

Requires Python 3.9+ and numpy.

## Command line

```
raupshell --preset ammonite -o ammonite.stl
raupshell -W 2 -D 0.1 -T 2.5 -S 1 --size 80 -o snail.stl
raupshell --preset gastropod --sinistral --thickness 0 -o solid-lefty.stl
```

Options: `--whorls` (number of revolutions; automatic by default), `--thickness` (wall thickness as a fraction of the aperture half-width, default 0.08; `0` gives a solid internal mould), `--size` (longest side in mm, default 60), `--steps` / `--segments` (mesh resolution), `--ascii`.

Presets: `ammonite`, `nautilus`, `evolute-ammonite`, `gastropod`, `turritella`, `snail`, `bivalve`, `brachiopod`, `open-coil`. These values are approximate positions in Raup's morphospace, not measurements of real species.

## Python

```python
from raupshell import ShellParams, build_mesh, write_stl, stl_bytes, whorls_overlap

params = ShellParams(W=2.0, D=0.3, T=0.0, S=1.0)
mesh = build_mesh(params).scaled(60)        # 60 mm across
write_stl(mesh, "shell.stl")                # or stl_bytes(mesh) for a web download
print(len(mesh.faces), mesh.volume, whorls_overlap(params))
```

`mesh.vertices` (n×3) and `mesh.faces` (m×3) are plain numpy arrays, so the mesh can be handed to trimesh, Open3D, three.js and so on.

## Geometry notes

- The coiling axis is z with the apex on top. The final aperture's outer margin is 1 unit from the axis until you call `scaled`, which sizes the model and stands it on z = 0.
- The mesh is closed and every edge is shared by exactly two faces, with normals facing outward. The number of whorls is rounded to whole `steps` per revolution.
- With a wall thickness the shell is hollow and open at the aperture, like a real shell, and the wall thickens as the shell grows. With thickness 0 it is filled to the aperture.
- **Overlapping whorls.** When a whorl wraps over the one before it (for a flat coil, whenever D < 1/W, Raup's own boundary), the shell grows the way a real one does: the existing shell clips the later addition. Each new whorl's wall stops where it meets an earlier whorl, and the earlier whorl's outer surface becomes the inner wall of the new whorl's chamber. The result is a single clean solid with no surfaces crossing, so no boolean union is needed before printing. `whorls_overlap(params)` reports whether this happens. With D = 0 and T = 0 every whorl would touch the axis at one point, so the mesh opens a microscopic umbilicus (about 1/4000 of the shell for a nautilus) to keep the surfaces crossing cleanly.
- The translation T is measured against the movement of the generating curve's centre away from the axis.

## Reference

Raup, D. M. (1966). Geometric analysis of shell coiling: general problems. *Journal of Paleontology* 40(5), 1178–1190.

## License

Copyright (C) 2026 Matthew Bauer

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full text.

Shells you generate with it are yours: the license covers the code, not the STL files it makes.
