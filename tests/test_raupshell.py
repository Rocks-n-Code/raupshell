from collections import Counter

import numpy as np
import pytest

from raupshell import PRESETS, ShellParams, build_mesh, stl_bytes, whorls_overlap
from raupshell.cli import main
from raupshell.model import surface_points


def edge_counts(mesh):
    """Directed edge -> count. A closed, consistently wound mesh uses each
    directed edge once and its reverse once."""
    f = mesh.faces
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return Counter(map(tuple, edges))


def assert_closed_and_oriented(mesh):
    counts = edge_counts(mesh)
    assert all(n == 1 for n in counts.values()), "edge used twice in the same direction"
    assert all((b, a) in counts for a, b in counts), "open edge"
    assert mesh.volume > 0


@pytest.mark.parametrize("name", sorted(PRESETS))
@pytest.mark.parametrize("thickness", [0.0, 0.1])
@pytest.mark.parametrize("dextral", [True, False])
def test_presets_make_closed_meshes(name, thickness, dextral):
    params = PRESETS[name].with_(thickness=thickness, dextral=dextral)
    mesh = build_mesh(params, steps_per_whorl=24, segments=12)
    assert_closed_and_oriented(mesh)
    assert np.isfinite(mesh.vertices).all()


def test_D_is_inner_over_outer_margin():
    p = ShellParams(W=2, D=0.4, T=0)
    pts = surface_points(p, 0.0, np.array([0.0, np.pi]))
    outer, inner = np.hypot(pts[:, 0], pts[:, 1])
    assert outer == pytest.approx(1.0)
    assert inner / outer == pytest.approx(0.4)


def test_W_is_growth_per_whorl():
    p = ShellParams(W=3, D=0.2, T=1.5, S=1.4)
    now = surface_points(p, 0.0, 0.7)
    earlier = surface_points(p, -2 * np.pi, 0.7)
    assert np.allclose(now, earlier * 3)


def test_T_translates_along_axis():
    p = ShellParams(W=2, D=0.2, T=2)
    centre_now = surface_points(p, 0.0, 0.0, inset=1.0)
    centre_before = surface_points(p, -2 * np.pi, 0.0, inset=1.0)
    dz = centre_before[2] - centre_now[2]
    dr = np.hypot(*centre_now[:2]) - np.hypot(*centre_before[:2])
    assert dz / dr == pytest.approx(2)


def test_sinistral_mirrors_dextral():
    a = surface_points(ShellParams(T=1), np.linspace(-6, 0, 5), 0.3)
    b = surface_points(ShellParams(T=1, dextral=False), np.linspace(-6, 0, 5), 0.3)
    assert np.allclose(a * [1, -1, 1], b)


@pytest.mark.parametrize("W,D,expected", [(2, 0.4, True), (2, 0.6, False), (4, 0.2, True), (4, 0.3, False)])
def test_planispiral_overlap_matches_raup(W, D, expected):
    assert whorls_overlap(ShellParams(W=W, D=D, T=0)) == expected  # overlap iff D < 1/W


def test_high_spire_separates_whorls():
    assert not whorls_overlap(ShellParams(W=2, D=0.1, T=5))


@pytest.mark.parametrize("params", [
    ShellParams(W=2, D=0.5, T=0),  # whorls just touch (Raup's D = 1/W)
    ShellParams(W=4, D=0.25, T=0, thickness=0),
    ShellParams(W=1.1, D=0, T=0, whorls=4),  # tight coil, many overlaps
    ShellParams(W=1.5, D=0, T=0.001, whorls=5),  # nearly flat, closed umbilicus
    ShellParams(W=8, D=0.05, T=0, thickness=0.6),
    ShellParams(W=2, D=0.2, T=0.3, S=3, whorls=2.5, dextral=False),
])
@pytest.mark.parametrize("res", [(24, 12), (31, 17)])
def test_overlap_edge_cases_make_closed_meshes(params, res):
    assert_closed_and_oriented(build_mesh(params, *res))


def _shell_volume(params, trimmed, n=200_000, seed=0):
    """Monte Carlo volume of the shell straight from the model: in the
    half-plane through the axis at each point, the shell's cross-section is
    the generating curves 0, 1, 2, ... revolutions apart. ``trimmed``:
    each whorl's wall is clipped by the whorls already there (cavity
    included). Otherwise the walls are simply added up, overlaps counted
    twice, which is what crossing surfaces amount to."""
    a, c = (1 - params.D) / 2, (1 + params.D) / 2
    b = a * params.S
    whorls = params.n_whorls
    rng = np.random.default_rng(seed)
    lo, hi = np.array([-1.0, -1.0, -params.T - b]), np.array([1.0, 1.0, b])
    pts = lo + (hi - lo) * rng.random((n, 3))
    r = np.hypot(pts[:, 0], pts[:, 1])
    spin = np.arctan2(pts[:, 1], pts[:, 0]) * (1 if params.dextral else -1)
    count = np.zeros(n)
    hull = np.zeros(n, dtype=bool)
    for k in range(int(whorls) + 2, -1, -1):  # oldest whorl first
        theta = np.mod(spin, 2 * np.pi) - 2 * np.pi * (k + 1)  # in (-2pi(k+1), -2pi k]
        exists = theta >= -2 * np.pi * whorls
        g = params.W ** (theta / (2 * np.pi))
        d2 = ((r - g * c) / (g * a)) ** 2 + ((pts[:, 2] + params.T * c * g) / (g * b)) ** 2
        inside = exists & (d2 < 1)
        wall = inside & (d2 >= (1 - params.thickness) ** 2)
        count += wall & ~hull if trimmed else wall
        hull |= inside
    return count.mean() * np.prod(hi - lo)


@pytest.mark.parametrize("name", ["ammonite", "snail", "turritella"])
def test_overlapping_whorls_are_clipped_by_the_existing_shell(name):
    params = PRESETS[name].with_(whorls=min(PRESETS[name].n_whorls, 4))
    assert whorls_overlap(params)
    mesh = build_mesh(params, steps_per_whorl=96, segments=64)
    trimmed = _shell_volume(params, trimmed=True)
    crossing = _shell_volume(params, trimmed=False)
    assert crossing > trimmed * 1.03  # the overlap is big enough to tell apart
    assert mesh.volume == pytest.approx(trimmed, rel=0.02)


def test_closed_umbilicus_planispiral_is_closed():
    # D = 0, T = 0 makes every whorl touch the axis at one point; the mesh
    # opens a microscopic umbilicus instead, and stays closed.
    for segments in (12, 17):
        mesh = build_mesh(ShellParams(W=3, D=0, T=0), steps_per_whorl=24, segments=segments)
        assert_closed_and_oriented(mesh)


def test_binary_stl_layout():
    mesh = build_mesh(ShellParams(), steps_per_whorl=12, segments=8)
    data = stl_bytes(mesh)
    n = int(np.frombuffer(data[80:84], "<u4")[0])
    assert n == len(mesh.faces)
    assert len(data) == 84 + 50 * n


def test_ascii_stl():
    mesh = build_mesh(ShellParams(), steps_per_whorl=6, segments=6)
    text = stl_bytes(mesh, binary=False).decode()
    assert text.startswith("solid") and text.count("facet normal") == len(mesh.faces)


def test_scaled_fits_size_and_sits_on_bed():
    mesh = build_mesh(PRESETS["gastropod"], steps_per_whorl=12, segments=8).scaled(50)
    lo, hi = mesh.bounds
    assert (hi - lo).max() == pytest.approx(50)
    assert lo[2] == pytest.approx(0)


def test_bad_params_rejected():
    for bad in [dict(W=1), dict(D=1), dict(D=-0.1), dict(S=0), dict(thickness=1)]:
        with pytest.raises(ValueError):
            ShellParams(**bad)


def test_cli_writes_file(tmp_path, capsys):
    out = tmp_path / "s.stl"
    assert main(["--preset", "ammonite", "-W", "2.5", "--size", "40", "-o", str(out)]) == 0
    assert out.stat().st_size > 84
    assert "W=2.5" in capsys.readouterr().out
