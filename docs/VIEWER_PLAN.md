# Web viewer plan (not built yet)

Goal: a web page where anyone can explore Raup's morphospace by moving W, D, T and S, see the shell update in 3D, and download an STL of what they see.

## Recommended architecture: static page, geometry in the browser

The model is a few lines of maths (see `src/raupshell/model.py`), so the viewer should compute the mesh in JavaScript. Sliders then update in a few milliseconds, the page can be hosted as plain static files (GitHub Pages or similar) with no server, and STL download happens in the browser.

The Python package stays the **reference implementation**: the CLI and the library for batch work and scripting, and the source of the test fixtures that keep the JS port honest.

Alternatives considered:

| Option | Why not the default |
|---|---|
| Python API (FastAPI) builds the mesh, browser only renders | Every slider move becomes a network round-trip, and it needs a server to host and pay for. Not needed: overlapping whorls are trimmed in the mesh code itself. |
| Run the Python package in the browser with Pyodide | About 10 MB download before the first shell appears, and numpy start-up is slow. Exact parity for free, but the JS port is small enough that this doesn't pay off. |

## Parity between Python and JS

1. Add `scripts/make_fixtures.py`: for each preset plus a few edge cases (D = 0, very large W, sinistral, thickness 0), write `viewer/fixtures/*.json` holding the params, `surface_points` at a fixed grid of (theta, phi), the vertex/face counts and the volume from `build_mesh`.
2. Port `surface_points`, `build_mesh`, `whorls_overlap` and the binary STL writer to `viewer/src/raup.js`, keeping the same vertex order and face winding.
3. Run the fixtures through the JS with Vitest. Points must match to about 1e-9, and counts and volume must match exactly. CI runs both pytest and Vitest.

## Page layout

- **3D view (main area)**: three.js `BufferGeometry` updated in place, OrbitControls, soft studio lighting, and a matte "shell" material with an optional growth-line texture (stripes driven by theta). Auto-frame the camera on parameter change. Toggle a cut-away (clipping plane through the coiling axis) so people can see the hollow interior and how each whorl is laid against the last.
- **Controls panel**
  - Sliders plus number boxes for W (log scale, 1.01 to 10 000), D, T and S.
  - Preset buttons using the same list as `presets.py`, exported to JSON by the fixtures script so there is one source.
  - Advanced settings: whorls (auto/manual), dextral/sinistral, wall thickness, mesh resolution.
  - An "overlapping whorls" indicator.
- **Morphospace map**: Raup's W–D diagram (log W on x, D on y) at the current T. A marker shows the current shell, the curve D = 1/W divides overlapping from non-overlapping coiling, and shaded fields show roughly where ammonoids, gastropods, bivalves and brachiopods fall. Click or drag on the map to set W and D. This is the part that makes it a morphospace explorer, not just a shell generator.
- **Download panel**: model size in mm, binary STL download (built from the same buffers, file name like `raup_W2_D0.3_T0_S1.stl`), and a triangle count and estimated file size so people don't download a 200 MB file by accident.
- **Share**: the parameters live in the URL hash (`#W=2&D=0.3&T=0&S=1`) so any shell can be linked to.

## Performance

- Build geometry in a Web Worker, coalescing slider drags so only the latest request is computed. Use a lower preview resolution while dragging and full resolution on release.
- Reuse typed arrays when the vertex count hasn't changed.
- Cap the resolution so the triangle count stays under about 2 million for downloads.

## Overlapping whorls (decided 2026-12-07)

Handled in `build_mesh` itself, with no boolean library: the existing shell clips later additions (each new whorl's wall is trimmed by the solid hull of the whorls already there). It works because every generating curve lies in a half-plane through the axis, where all cross-sections are scaled copies of one circle (after dividing z by S). The trim angles are therefore constant along the coil, the trim vertices of two whorls coincide and are shared, and the flat faces where trimming starts or stops are filled by ear clipping. See the `mesh.py` module docstring. The JS port must port this too (`_Sections`, the quad classification, welding and `_flat_faces`). Parity fixtures should include overlapping presets and the D = 0, T = 0 case, which opens a tiny umbilicus.

## Build order

1. Fixtures script and JS port with parity tests.
2. Minimal page: three.js view, the four sliders, binary STL download.
3. Worker, preview/full resolution and URL sharing.
4. Morphospace map.
5. Presets UI, cut-away view and styling.
6. (Overlap handling is already part of the mesh port in step 1.)
7. Deploy as a static site, and add a link from the README.

## Proposed layout

```
viewer/
  index.html
  src/raup.js        # port of model.py + mesh.py + stl.py
  src/worker.js      # builds meshes off the main thread
  src/main.js        # UI, three.js scene, morphospace map
  fixtures/*.json    # generated by scripts/make_fixtures.py
  test/raup.test.js  # Vitest parity tests
scripts/make_fixtures.py
```

Tooling: Vite for dev/build, three.js and Vitest as the only JS dependencies.
