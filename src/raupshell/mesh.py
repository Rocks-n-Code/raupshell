"""Turn a Raup shell into a closed triangle mesh.

Overlapping whorls
------------------
When a whorl wraps over the one before it, the shell grows the way a real
one does: the existing shell clips the later addition. A point of the wall
laid down at coiling angle theta is kept only if it lies outside every
whorl that already exists there (theta - 2 pi, theta - 4 pi, ...), counting
that whorl's cavity as part of it. The earlier walls are never cut, so the
older whorl's outer surface becomes the inner (dorsal) wall of the newer
whorl's chamber, as in an ammonite or nautilus.

Every generating curve lies in the half-plane through the axis at its own
angle, so the shell's cross-section in any such half-plane is the union of
the cross-sections one, two, ... revolutions apart. With z divided by S, all
of them are circles: concentric for the outer and inner wall of one
section, and scaled copies (by W per revolution) of each other. The shell is
self-similar, so the trim lines lie at the same phi on every ring.
``build_mesh`` adds those angles to the rings, shares the trim vertices
between the whorls that meet there, keeps the quads that lie on the
boundary of the solid, and closes the flat faces that appear where the
trimming starts or stops (the apex, the lip, and one revolution in from
each).
"""

from dataclasses import dataclass
import math

import numpy as np

from .model import ShellParams, generating_curve, surface_points

_TWO_PI = 2 * np.pi
_EPS = 1e-6  # relative offset used to look at either side of a surface
_VOTES = (0.3, 0.5, 0.7)  # where along an arc to test which side is solid


@dataclass
class Mesh:
    vertices: np.ndarray  # (n, 3) float
    faces: np.ndarray  # (m, 3) int, counter-clockwise seen from outside

    @property
    def face_normals(self):
        v = self.vertices[self.faces]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        length = np.linalg.norm(n, axis=1, keepdims=True)
        return np.divide(n, length, out=np.zeros_like(n), where=length > 0)

    @property
    def volume(self):
        v = self.vertices[self.faces]
        return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6)

    @property
    def bounds(self):
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def scaled(self, size):
        """Copy scaled so the longest side of the bounding box is ``size``,
        and moved so it sits on z = 0 centred over the origin."""
        lo, hi = self.bounds
        factor = size / float((hi - lo).max())
        centre = (lo + hi) / 2
        offset = np.array([centre[0], centre[1], lo[2]])
        return Mesh((self.vertices - offset) * factor, self.faces.copy())

    def flipped(self):
        return Mesh(self.vertices, self.faces[:, ::-1].copy())


# --------------------------------------------------------------------------
# Cross-sections in one half-plane, in (r, z / S) coordinates


class _Sections:
    """The circles that make up the shell's cross-section in a half-plane.

    Ring ``i`` of the mesh sits at theta_i = 2 pi (i - last) / steps, so the
    half-plane of ring i also holds the sections at ring positions
    i + k * steps. Positions may be fractional (between rings).
    """

    def __init__(self, params, steps, last):
        a, _, c = generating_curve(params)
        self.W = params.W
        self.steps, self.last = steps, last
        self.centre = np.array([c, -params.T * c / params.S])
        self.radius = {"O": a, "I": a * (1 - params.thickness)}
        self.hollow = params.thickness > 0
        self.kmax = last // steps + 1

    def scale(self, pos):
        return self.W ** ((np.asarray(pos, dtype=float) - self.last) / self.steps)

    def point(self, surf, pos, phi, factor=1.0):
        """(r, z/S) of a point on surface ``surf`` ('O' outer, 'I' inner) of
        the section at ring position ``pos``; ``factor`` scales the radius."""
        g = self.scale(pos)[..., None]
        u = np.stack([np.cos(phi), np.sin(phi)], axis=-1)
        return g * (self.centre + self.radius[surf] * factor * u)

    def solid(self, pts, pos, mode):
        """Whether points of the half-plane of ring position ``pos`` lie in
        the shell's wall.

        mode 'mid': every section from ring 0 to ring ``last`` exists (used
            between rings). '+' / '-': just after / just before the
            half-plane of an integer ring, where the section at ring 0 only
            exists after, and the one at ring ``last`` only before.
        """
        pts = np.asarray(pts, dtype=float)
        pos = np.broadcast_to(np.asarray(pos, dtype=float), pts.shape[:-1])
        solid = np.zeros(pts.shape[:-1], dtype=bool)
        hull = np.zeros_like(solid)  # inside an earlier whorl
        r_out2, r_in2 = self.radius["O"] ** 2, self.radius["I"] ** 2
        for k in range(-self.kmax, self.kmax + 1):  # oldest section first
            idx = pos + k * self.steps
            if mode == "mid":
                exists = (idx >= 0) & (idx <= self.last)
            elif mode == "+":
                exists = (idx >= 0) & (idx < self.last)
            else:
                exists = (idx > 0) & (idx <= self.last)
            if not exists.any():
                continue
            g = self.scale(idx)
            d2 = ((pts - g[..., None] * self.centre) ** 2).sum(-1) / g ** 2
            inside = exists & (d2 < r_out2)
            wall = inside & ~(d2 < r_in2) if self.hollow else inside
            solid |= wall & ~hull  # the existing shell clips later whorls
            hull |= inside
        return solid

    def crossings(self, sx, sy, k):
        """Where surface ``sx`` of a section meets surface ``sy`` of the
        section k revolutions later, as (phi on sx, phi on sy) pairs."""
        c0, rx = self.centre, self.radius[sx]
        s = self.W ** k
        c1, ry = c0 * s, self.radius[sy] * s
        d = c1 - c0
        dist = math.hypot(*d)
        if dist == 0 or dist >= rx + ry or dist <= abs(rx - ry):
            return []
        along = (rx * rx - ry * ry + dist * dist) / (2 * dist)
        h2 = rx * rx - along * along
        if h2 <= (1e-6 * min(rx, ry)) ** 2:  # touching: no crossing
            return []
        h = math.sqrt(h2)
        base = c0 + along * d / dist
        perp = np.array([-d[1], d[0]]) / dist
        out = []
        for p in (base + h * perp, base - h * perp):
            px = math.atan2(p[1] - c0[1], p[0] - c0[0]) % _TWO_PI
            py = math.atan2(p[1] - c1[1], p[0] - c1[0]) % _TWO_PI
            out.append((px, py))
        return out


# --------------------------------------------------------------------------
# Small planar helpers for the flat faces


def _cross2(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _signed_area(p):
    return 0.5 * float(_cross2(p, np.roll(p, -1, axis=0)).sum())


def _point_in_polygon(pt, poly):
    x, y = pt
    a, b = poly, np.roll(poly, -1, axis=0)
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool(np.count_nonzero(crosses & (x < xi)) % 2)


def _segment_clear(p, q, a, b, tol):
    """True if segment p-q has some length, properly crosses none of the
    segments a-b and passes through none of their ends. Segments that touch
    p or q at an end are ignored."""
    length = np.hypot(*(q - p))
    if length <= tol:
        return False
    # No vertex on the open segment (a bridge through a pinch point).
    t = ((a - p) @ (q - p)) / length ** 2
    off = np.abs(_cross2(q - p, a - p)) / length
    if ((t > 1e-9) & (t < 1 - 1e-9) & (off <= tol)).any():
        return False
    touching = (
        (np.abs(a - p).max(1) <= tol) | (np.abs(b - p).max(1) <= tol)
        | (np.abs(a - q).max(1) <= tol) | (np.abs(b - q).max(1) <= tol)
    )
    d1 = _cross2(q - p, a - p)
    d2 = _cross2(q - p, b - p)
    d3 = _cross2(b - a, p - a)
    d4 = _cross2(b - a, q - a)
    hit = (d1 * d2 < 0) & (d3 * d4 < 0) & ~touching
    return not hit.any()


def _bridge_holes(outer, holes, xy):
    """Join holes to the outer loop with zero-width bridges, giving one
    polygon (a list of vertex ids). ``outer`` is counter-clockwise and the
    holes clockwise."""
    poly = list(outer)
    holes = sorted(holes, key=lambda h: -xy[h][:, 0].max())
    span = float(np.ptp(xy[poly], axis=0).max()) or 1.0
    tol = 1e-9 * span
    for n, hole in enumerate(holes):
        loops = [poly] + holes[n:]
        a = np.concatenate([xy[l] for l in loops])
        b = np.concatenate([xy[np.roll(l, -1)] for l in loops])
        hp, pp = xy[hole], xy[poly]
        dist = np.linalg.norm(hp[:, None] - pp[None], axis=-1)
        for flat in np.argsort(dist, axis=None):
            hi, pj = np.unravel_index(flat, dist.shape)
            if not _segment_clear(hp[hi], pp[pj], a, b, tol):
                continue
            # The bridge must run through the face, not outside it.
            middle = (hp[hi] + pp[pj]) / 2
            if _point_in_polygon(middle, xy[poly]) and not any(
                _point_in_polygon(middle, xy[h]) for h in holes[n:]
            ):
                break
        else:
            raise RuntimeError("could not join a hole in a flat face")
        hole = list(hole)
        poly = poly[: pj + 1] + hole[hi:] + hole[: hi + 1] + poly[pj:]
    return poly


def _ear_clip(poly, xy):
    """Triangulate a simple counter-clockwise polygon (vertex ids)."""
    idx = list(poly)
    pts_all = xy[idx]
    span = float(np.ptp(pts_all, axis=0).max()) or 1.0
    tol = 1e-14 * span * span
    tris = []
    while len(idx) > 3:
        p = xy[idx]
        prev, nxt = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
        turn = _cross2(p - prev, nxt - p)
        reflex = np.flatnonzero(turn <= tol)
        chosen = None
        for i in np.flatnonzero(turn > tol):
            a, b, c = prev[i], p[i], nxt[i]
            q = p[reflex]
            same = (
                (np.abs(q - a).max(1) <= 1e-12 * span) | (np.abs(q - b).max(1) <= 1e-12 * span)
                | (np.abs(q - c).max(1) <= 1e-12 * span)
            )
            inside = (_cross2(b - a, q - a) > tol) & (_cross2(c - b, q - b) > tol) & (_cross2(a - c, q - c) > tol)
            if not (inside & ~same).any():
                chosen = i
                break
        if chosen is None:  # degenerate polygon: take the least-bad corner
            chosen = int(np.argmax(turn))
        m = len(idx)
        tris.append((idx[chosen - 1], idx[chosen], idx[(chosen + 1) % m]))
        del idx[chosen]
    tris.append(tuple(idx))
    return tris


def _trace_loops(edges, xy):
    """Chain directed edges (face on the left) into closed loops."""
    out = {}
    for n, (a, _) in enumerate(edges):
        out.setdefault(a, []).append(n)
    used = np.zeros(len(edges), dtype=bool)
    loops = []
    for start in range(len(edges)):
        if used[start]:
            continue
        loop, e = [], start
        while True:
            used[e] = True
            a, b = edges[e]
            loop.append(a)
            if b == edges[start][0]:
                break
            cands = [f for f in out.get(b, []) if not used[f]]
            if not cands:
                raise RuntimeError("open edge chain while closing a flat face")
            if len(cands) > 1:
                # Leave the vertex along the first edge clockwise from the
                # way we came in, so the face stays on the left.
                back = xy[a] - xy[b]
                base = math.atan2(back[1], back[0])
                def cw(f):
                    d = xy[edges[f][1]] - xy[b]
                    return (base - math.atan2(d[1], d[0])) % _TWO_PI or _TWO_PI
                cands.sort(key=cw)
            e = cands[0]
        loops.append(loop)
    return loops


def _fill_face(edges, xy):
    """Triangles filling the planar region bounded by ``edges`` (directed,
    region on the left, in the 2D coordinates ``xy``)."""
    loops = _trace_loops(edges, xy)
    outers, holes = [], []
    for loop in loops:
        (outers if _signed_area(xy[loop]) > 0 else holes).append(loop)
    if not outers:
        raise RuntimeError("flat face without an outer boundary")
    owned = {n: [] for n in range(len(outers))}
    for hole in holes:
        if len(outers) == 1:
            owned[0].append(hole)
            continue
        hp = xy[hole]
        probe = hp.mean(axis=0) if _point_in_polygon(hp.mean(axis=0), hp) else hp[0]
        best = min(
            (n for n, o in enumerate(outers) if _point_in_polygon(probe, xy[o])),
            key=lambda n: _signed_area(xy[outers[n]]),
            default=0,
        )
        owned[best].append(hole)
    tris = []
    for n, outer in enumerate(outers):
        tris.extend(_ear_clip(_bridge_holes(outer, owned[n], xy), xy))
    return tris


# --------------------------------------------------------------------------


def _open_umbilicus(params, gap=1e-3):
    """With D = 0 and T = 0 every whorl touches the axis at the same point,
    so each whorl's outline touches the next one's instead of crossing it,
    leaving slivers of zero width. Nudge D just enough that they cross
    cleanly: the umbilicus this opens is ``gap`` of the smaller whorl's
    radius wide (about 1/4000 of the shell for a nautilus)."""
    a, _, c = generating_curve(params)
    centre = c * math.hypot(1, params.T / params.S)
    if (centre - a) * (params.W - 1) / a >= gap:
        return params
    D = gap * a / (params.W - 1)
    return params.with_(D=min(max(params.D, D), 0.5))


def build_mesh(params=None, steps_per_whorl=96, segments=48):
    """Mesh of a shell.

    steps_per_whorl: samples along the coil per revolution.
    segments: samples around the generating curve.

    With ``params.thickness > 0`` the shell is a hollow tube with a wall that
    thickens as it grows, open at the aperture like a real shell. With
    thickness 0 it is a solid filled to the aperture (an internal mould).
    Where whorls overlap, each new whorl is trimmed by the shell that is
    already there (see the module docstring). The mesh is closed and every
    edge is shared by exactly two faces.
    """
    params = _open_umbilicus(params or ShellParams())
    steps = int(steps_per_whorl)
    # Whole steps per revolution, so ring i and ring i + steps lie in the
    # same half-plane and the trim vertices of two whorls coincide.
    last = max(int(round(params.n_whorls * steps)), 1)
    rings = last + 1
    pos = np.arange(rings)
    theta = _TWO_PI * (pos - last) / steps
    sec = _Sections(params, steps, last)
    surfs = ["O", "I"] if sec.hollow else ["O"]
    inset = {"O": 0.0, "I": params.thickness}

    # Trim angles: where each surface meets the surfaces of the sections
    # k revolutions later (the pairs are welded below).
    breaks = {s: [] for s in surfs}
    pairs = []  # (surf_x, phi_x, surf_y, phi_y, k)
    for k in range(1, sec.kmax + 1):
        if k * steps > last:
            break
        for sx in surfs:
            for sy in surfs:
                for px, py in sec.crossings(sx, sy, k):
                    breaks[sx].append(px)
                    breaks[sy].append(py)
                    pairs.append((sx, px, sy, py, k))

    # Angles around each ring: uniform samples plus the trim angles, with
    # uniform samples that crowd a trim angle dropped.
    phis = {}
    uniform = np.linspace(0.0, _TWO_PI, segments, endpoint=False)
    for s in surfs:
        b = np.unique(np.round(np.asarray(breaks[s]) % _TWO_PI, 12))
        if len(b):
            gap = np.abs((uniform[:, None] - b[None, :] + np.pi) % _TWO_PI - np.pi).min(1)
            keep = uniform[gap > 0.3 * _TWO_PI / segments]
        else:
            keep = uniform
        phis[s] = np.sort(np.concatenate([keep, b]))

    def phi_index(s, phi):
        d = np.abs((phis[s] - phi + np.pi) % _TWO_PI - np.pi)
        return int(np.argmin(d))

    # Vertices: one grid per surface.
    blocks, grid, vsurf, vring, vj = [], {}, [], [], []
    start = 0
    for si, s in enumerate(surfs):
        n = len(phis[s])
        T, P = np.meshgrid(theta, phis[s], indexing="ij")
        blocks.append(surface_points(params, T, P, inset=inset[s]).reshape(-1, 3))
        grid[s] = start + np.arange(rings * n, dtype=np.int64).reshape(rings, n)
        vsurf.append(np.full(rings * n, si))
        vring.append(np.repeat(pos, n))
        vj.append(np.tile(np.arange(n), rings))
        start += rings * n
    vertices = np.concatenate(blocks)
    vsurf, vring, vj = (np.concatenate(x) for x in (vsurf, vring, vj))

    # Weld: the trim vertex of a later whorl is the same point as the one on
    # the earlier whorl it meets.
    canon = np.arange(len(vertices), dtype=np.int64)
    for sx, px, sy, py, k in pairs:
        jx, jy = phi_index(sx, px), phi_index(sy, py)
        i = np.arange(0, rings - k * steps)
        canon[grid[sy][i + k * steps, jy]] = grid[sx][i, jx]
    for _ in range(8):
        nxt = canon[canon]
        if np.array_equal(nxt, canon):
            break
        canon = nxt

    # Quads between rings: keep those on the boundary of the solid.
    faces_pre = []
    for s in surfs:
        n = len(phis[s])
        ph = phis[s]
        dphi = (np.roll(ph, -1) - ph) % _TWO_PI
        mid_pos = pos[:-1] + 0.5
        # The wall lies inside the outer surface and outside the inner one.
        wall_side, other_side = (1 - _EPS, 1 + _EPS) if s == "O" else (1 + _EPS, 1 - _EPS)
        # Look at three points along each quad's arc and take the majority, so
        # a point where two whorls just touch can't decide on its own.
        votes = np.zeros((rings - 1, n), dtype=int)
        for frac in _VOTES:
            PP, FF = np.meshgrid(mid_pos, ph + frac * dphi, indexing="ij")
            on_wall = sec.solid(sec.point(s, PP, FF, wall_side), PP, "mid")
            on_other = sec.solid(sec.point(s, PP, FF, other_side), PP, "mid")
            votes += np.where(on_wall & ~on_other, 1, 0) + np.where(on_other & ~on_wall, 100, 0)
        g = grid[s]
        i, j = np.meshgrid(np.arange(rings - 1), np.arange(n), indexing="ij")
        j1 = (j + 1) % n
        v00, v10, v11, v01 = g[i, j], g[i + 1, j], g[i + 1, j1], g[i, j1]
        tri_a = np.stack([v00, v10, v11], -1)
        tri_b = np.stack([v00, v11, v01], -1)
        if s == "I":  # the inner wall faces the cavity
            tri_a, tri_b = tri_a[..., ::-1], tri_b[..., ::-1]
        normal = votes % 100 >= 2
        inverse = votes // 100 >= 2
        for mask, flip in ((normal, False), (inverse, True)):
            for t in (tri_a, tri_b):
                sel = t[mask]
                faces_pre.append(sel[:, ::-1] if flip else sel)
    faces_pre = np.concatenate(faces_pre).astype(np.int64)
    faces = canon[faces_pre]

    # Flat faces: close every open loop of edges. They lie in the
    # half-planes of the first and last rings.
    faces = np.concatenate([faces, _flat_faces(params, sec, faces, faces_pre,
                                               vertices, vsurf, vring, vj, surfs, phis)])

    used, faces = np.unique(faces, return_inverse=True)
    mesh = Mesh(vertices[used], faces.reshape(-1, 3).astype(np.int64))
    # Mirroring (sinistral coiling) or the phi direction can turn the whole
    # surface inside out; make the normals face outward.
    return mesh.flipped() if mesh.volume < 0 else mesh


def _flat_faces(params, sec, faces, faces_pre, vertices, vsurf, vring, vj, surfs, phis):
    """Triangles that close the open edges left after trimming: flat faces
    in the half-planes where the solid starts or stops (apex, lip, and where
    the trimming against an earlier or later whorl begins or ends)."""
    e_post = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).astype(np.int64)
    e_pre = np.concatenate([faces_pre[:, [0, 1]], faces_pre[:, [1, 2]], faces_pre[:, [2, 0]]])
    key = e_post[:, 0] * len(vertices) + e_post[:, 1]
    rkey = e_post[:, 1] * len(vertices) + e_post[:, 0]
    if len(np.unique(key)) != len(key):
        raise RuntimeError("an edge is used twice in the same direction")
    open_ = ~np.isin(key, rkey)
    if not open_.any():
        return np.zeros((0, 3), dtype=np.int64)
    bpost, bpre = e_post[open_], e_pre[open_]

    u, v = bpre[:, 0], bpre[:, 1]
    if not (np.array_equal(vring[u], vring[v]) and np.array_equal(vsurf[u], vsurf[v])):
        raise RuntimeError("open edge that does not run around a ring")
    ring = vring[u]
    surf_names = np.array(surfs)[vsurf[u]]
    pa = np.array([phis[s][j] for s, j in zip(surf_names, vj[u])])
    pb = np.array([phis[s][j] for s, j in zip(surf_names, vj[v])])
    span = (pb - pa + np.pi) % _TWO_PI - np.pi

    # 2D coordinates of every vertex in its half-plane.
    r = np.hypot(vertices[:, 0], vertices[:, 1])
    xy = np.stack([r, vertices[:, 2] / params.S], axis=-1)
    a, b = bpost[:, 1], bpost[:, 0]  # each cap edge runs a -> b
    d = xy[b] - xy[a]

    # For points along each edge's arc, find which side of the edge the flat
    # face is on (the side where the solid starts or stops at this
    # half-plane) and which way it faces; take the majority over the points.
    results = []
    for frac in _VOTES:
        phi = pa + frac * span
        pts = {}
        for name, f in (("arc", 1.0), ("in", 1 - _EPS), ("out", 1 + _EPS)):
            pts[name] = np.zeros((len(u), 2))
            for s in surfs:
                sel = surf_names == s
                pts[name][sel] = sec.point(s, ring[sel], phi[sel], f)
        res = np.zeros(len(u), dtype=int)  # 0: undecided
        for name in ("in", "out"):
            before, after = sec.solid(pts[name], ring, "-"), sec.solid(pts[name], ring, "+")
            left = _cross2(d, pts[name] - pts["arc"]) > 0
            # code: facing (+1 / -1) times 1 or 2 for face on the left / right
            code = np.where(before, 1, -1) * np.where(left, 1, 2)
            hit = before != after
            res = np.where(hit & (res == 0), code, np.where(hit, 99, res))
        results.append(res)
    results = np.array(results)

    groups = {}
    for n in range(len(u)):
        votes = results[:, n]
        vals, counts = np.unique(votes[(votes != 0) & (np.abs(votes) <= 2)], return_counts=True)
        if not len(vals) or counts.max() < 2:
            raise RuntimeError("could not place a flat face")
        code = int(vals[np.argmax(counts)])
        facing, left = (1 if code > 0 else -1), abs(code) == 1
        plane = int(ring[n]) % sec.steps
        groups.setdefault((plane, facing), []).append((a[n], b[n], left))

    tris = []
    for (plane, facing), items in groups.items():
        lefts = {it[2] for it in items}
        if len(lefts) != 1:
            raise RuntimeError("inconsistent flat face")
        mirror = not lefts.pop()
        pxy = xy * ([1, -1] if mirror else [1, 1])
        edges = [(a, b) for a, b, _ in items]
        tris.extend(_fill_face(edges, pxy))
    return np.array(tris, dtype=np.int64).reshape(-1, 3)


def whorls_overlap(params, samples=256):
    """True if each whorl cuts into the one before it.

    Checks whether the generating curve from one revolution earlier (smaller
    by 1/W, shifted up the axis) pokes inside the current one. For a
    planispiral shell (T = 0) this reduces to Raup's D < 1/W.
    """
    a, b, c = generating_curve(params)
    phi = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    shrink = 1 / params.W
    r = shrink * (c + a * np.cos(phi))
    z = shrink * (-params.T * c + b * np.sin(phi))
    # Current curve: centre (c, -T*c), semi-axes (a, b).
    inside = ((r - c) / a) ** 2 + ((z + params.T * c) / b) ** 2 < 1 - 1e-9
    return bool(inside.any())
