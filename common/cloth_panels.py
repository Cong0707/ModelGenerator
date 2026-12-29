"""Cut and face a sampled textile grid without losing the source of a vertex or loop.

Logical coordinates belong to the pattern, not to the host mesh. A cut can remove
cells, the lining may stop short, and a turned edge can introduce extra rail vertices.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np

from common.kinds import Bools, F64, Ints
from common.pleating import panel_quads


def unit(v: F64) -> F64:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def normals(ps: F64, ring: bool = False) -> F64:
    """Outward normal for material coordinates stored column first."""
    across = np.roll(ps, -1, 0) - np.roll(ps, 1, 0) if ring else np.gradient(ps, axis=0)
    return unit(np.cross(np.gradient(ps, axis=1), across))


def radial_pair(p: F64, axis_y: float, offset: float) -> F64:
    """Two plies of a radial graph; use its axis rather than noisy local crease normals."""
    x, y = p[..., 0], p[..., 1] - axis_y
    scale = 1. + offset / np.maximum(np.hypot(x, y), 1e-6)
    return np.stack((p, np.stack((x * scale, axis_y + y * scale, p[..., 2]), -1)))


class PlyMap:
    """One cutting plan for geometry, face labels, UV corners and correspondence.

    Detached plies carry registered UVs on opposing faces. Paired cells instead
    keep the same first corner on the lining and follow each other in draw order.
    """
    def __init__(self, shape: tuple[int, int], *, ring: bool = False, by_column: bool = False,
                 keep: Bools | None = None, lining: Bools | None = None, inward: bool = False,
                 paired: bool = False) -> None:
        size = shape[0] * shape[1]
        grid = np.arange(size).reshape(shape)
        cells = panel_quads(grid, ring=ring, by_column=by_column)
        self.shape = cells.shape[:2]
        if keep is None:
            keep = np.ones(self.shape, bool)
        if keep.shape != self.shape or (lining is not None and lining.shape != self.shape):
            raise ValueError(f"Cut mask does not fit panel cells {self.shape}")
        self.keep = keep
        self.cells = cells[keep]
        if not len(self.cells):
            raise ValueError("Pattern cut removed every cell")
        self.ring, self.inward = ring, inward
        self.cols = shape[0] if by_column else shape[1]
        self.stride = shape[1] if by_column else 1
        self.lined = np.ones(len(self.cells), bool) if lining is None else lining[keep]
        self.outer = np.unique(self.cells)
        self.inner = self.outer if lining is None else np.unique(self.cells[self.lined])
        self.source = np.concatenate((self.outer, self.inner))
        self.back = np.full(size, -1, int)
        self.back[self.inner] = len(self.outer) + np.arange(len(self.inner))
        index = np.full(size, -1, int)
        index[self.outer] = np.arange(len(self.outer))
        faces = self.cells[:, ::-1] if inward else self.cells
        back = self.back[faces[self.lined]]
        self.under = np.zeros(len(faces) + len(back), bool)
        offset = np.flatnonzero(self.lined) + 1 if paired else len(faces)
        self.under[np.arange(len(back)) + offset] = True
        self.faces = np.empty((len(self.under), 4), int)
        self.faces[~self.under] = index[faces]
        self.faces[self.under] = back[:, (0, 3, 2, 1)] if paired else back[:, ::-1]

    def points(self, outside: F64, inside: F64) -> F64:
        return np.concatenate((outside.reshape(-1, 3)[self.outer], inside.reshape(-1, 3)[self.inner]))

    def materials(self, front: int | Ints, back: int | Ints) -> Ints:
        slots = np.empty(len(self.under), int)
        slots[~self.under] = np.broadcast_to(front, self.shape)[self.keep]
        slots[self.under] = np.broadcast_to(back, self.shape)[self.keep][self.lined]
        return slots

    def loops(self, u: F64, v: F64, period: float = 1.) -> F64:
        """Repeat the two corners after the seam, never the mesh vertices."""
        base = np.stack((u, v), -1).reshape(-1, 2)[self.cells]
        if self.ring:
            seam = (self.cells[:, 3] // self.stride) % self.cols == 0
            base[seam, 2:, 0] += period
        if self.inward:
            base = base[:, ::-1]
        loops = np.empty((len(self.under), 4, 2))
        loops[~self.under], loops[self.under] = base, base[self.lined]
        return loops.reshape(-1, 2)


@dataclass(slots=True)
class Net:
    """Finished panel, including the flat pattern sample carrying every vertex."""
    points: F64
    faces: Ints
    mat: Ints
    u: F64
    v: F64
    col: Ints
    row: Ints

    def loops(self, period: float, size: tuple[float, float]) -> F64:
        u = self.u[self.faces]
        u = u + np.where(u < u.max(1, keepdims=True) - period / 2, period, 0.)
        return np.stack((u.ravel() / size[0], self.v[self.faces].ravel() / size[1]), 1)


def _lining(v: F64, face: float | F64, left: int, right: int, hem: bool, ring: bool) -> Bools:
    """Visible depth is measured from the hem independently in each column."""
    cols = len(v)
    a = np.arange(cols if ring else cols - 1)
    b = (a + 1) % cols
    height = np.broadcast_to(np.asarray(face, float), (cols,))
    reach = np.maximum(height[a], height[b])
    lined = np.maximum(v[a, :-1], v[b, :-1]) <= reach[:, None]
    if hem:
        lined[:, -1] |= reach > 0
    if not ring:
        lined[(a < left) | (a >= len(a) - right)] = True
    return lined


def _walks(
    nc: int, nr: int, left: int, right: int, hem: bool, ring: bool, ends: bool
) -> list[tuple[list[tuple[int, int]], bool]]:
    """the border as walks over (column, row) and whether they close: down the left side, along the hem, up the right
    side"""
    foot = [(i, nr - 1) for i in range(nc)]
    if ring:
        top = [(i, 0) for i in range(nc)][::-1]
        return [(foot, True), (top, True)] if ends else [(foot, True)]
    side = nr - (1 if hem else 0)
    w = [(0, j) for j in range(side)] if left else []
    w += foot if hem else []
    w += [(nc - 1, j) for j in range(side)][::-1] if right else []
    if ends:
        w += [(i, 0) for i in range(1, nc - 1)][::-1]
    return [(w, ends)]


@dataclass(frozen=True, slots=True)
class Turnover:
    """A folded binding: revolved rails plus a thinner feather at lining run-out."""
    rim: float
    feather: float
    steps: int
    allowance: float

    def close(self, ps: F64, base: F64, ns: F64, u: F64, v: F64, th: float | F64, face: float | F64,
              left: int = 1, right: int = 1, hem: bool = True, ring: bool = False, ends: bool = False) -> Net:
        nc, nr = u.shape
        lined = _lining(v, face, left, right, hem, ring)
        cut = PlyMap(u.shape, ring=ring, by_column=True, lining=lined, paired=True)
        free = np.zeros(u.shape, bool)
        free.ravel()[cut.cells[~cut.lined]] = True
        walks = _walks(nc, nr, left, right, hem, ring, ends)
        for walk, _ in walks:
            for i, j in walk:
                free[i, j] = False
        thick = np.where(free, self.feather, np.broadcast_to(np.asarray(th, float), u.shape))
        inside = base - ns * thick[..., None]
        points = [cut.points(ps, inside)]
        faces, mat = [cut.faces], [cut.materials(0, 1)]
        col, row = [cut.source // nr], [cut.source % nr]
        us, vs = [u.ravel()[cut.source]], [v.ravel()[cut.source]]
        n = len(cut.source)
        for walk, loop in walks:
            if not walk:
                continue
            a, b = np.asarray(walk).T
            m = len(a)
            po, pi = ps[a, b], inside[a, b]
            ce, r = (po + pi) / 2, np.linalg.norm(po - pi, axis=1, keepdims=True) / 2
            nn = unit(po - pi)
            d = np.zeros_like(nn)
            du, dv = np.zeros(m), np.zeros(m)
            # At a corner add both outgoing tangents before projecting into the cloth.
            for active, mask, di, dj in ((hem or ring, b == nr - 1, 0, 1), (ends, b == 0, 0, -1),
                                         (left and not ring, a == 0, -1, 0),
                                         (right and not ring, a == nc - 1, 1, 0)):
                if active:
                    d[mask] += unit(po[mask] - ps[a[mask] - di, b[mask] - dj])
                    du[mask] += di
                    dv[mask] -= dj
            d = unit(d - nn * (d * nn).sum(1, keepdims=True))
            rows = [a * nr + b]
            for step in range(1, self.steps):
                g = math.radians(180 * step / self.steps)
                points.append(ce + (nn * math.cos(g) + d * math.sin(g)) * r)
                rows.append(n + np.arange(m))
                n += m
                col.append(a)
                row.append(b)
                offset = self.allowance * self.rim * math.sin(g)
                us.append(np.clip(u[a, b] + du * offset, 0, None))
                vs.append(np.maximum(v[a, b] + dv * offset, 0))
            rows.append(cut.back[a * nr + b])
            rim = panel_quads(np.stack(rows, axis=1), ring=loop, by_column=True).reshape(-1, 4)
            faces.append(rim)
            mat.append(np.zeros(len(rim), int))
        return Net(*(np.concatenate(q) for q in (points, faces, mat, us, vs, col, row)))


class Patch(NamedTuple):
    """Bilinear attachment on the actual cut grid; keep the four support indices for skinning."""
    points: F64
    normals: F64
    u: F64
    v: F64

    def at(self, u: F64, v: F64) -> tuple[F64, F64, Ints, F64]:
        nc, nr = self.u.shape
        i = np.zeros(len(u), int)
        j = np.full(len(u), nr - 2, int)
        # Alternate monotone searches. Batch all samples in a shared row/column.
        for _ in range(3):
            for row in np.unique(j):
                mask = j == row
                i[mask] = np.clip(np.searchsorted(self.u[:, row], u[mask]) - 1, 0, nc - 2)
            for col in np.unique(i):
                mask = i == col
                j[mask] = np.clip(nr - 1 - np.searchsorted(self.v[col, ::-1], v[mask]), 0, nr - 2)
        f = np.clip((u - self.u[i, j]) / np.maximum(self.u[i + 1, j] - self.u[i, j], 1e-9), 0, 1)
        g = np.clip((self.v[i, j] - v) / np.maximum(self.v[i, j] - self.v[i, j + 1], 1e-9), 0, 1)
        start = i * nr + j
        idx = np.stack((start, start + nr, start + 1, start + nr + 1), 1)
        shares = np.stack(((1 - f) * (1 - g), f * (1 - g), (1 - f) * g, f * g), 1)

        def mean(of: F64) -> F64:
            return (of.reshape(-1, 3)[idx] * shares[..., None]).sum(1)

        return mean(self.points), unit(mean(self.normals)), idx, shares
