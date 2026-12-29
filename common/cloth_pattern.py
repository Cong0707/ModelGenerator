"""Cut coordinates and lined panels. Measurements are taken before adding the seam relief."""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    from collections.abc import Sequence
    from itertools import pairwise
    import math

    import numpy as np

    from common import top_cloth, top_relief
    from common.kinds import F64, Ints
    from common.top_geo import gnorm, ss, unit


    def stations(knots: Sequence[float | F64], divisions: Sequence[int] | dict[int, int]) -> F64:
        """Keep control stations exactly once. A vector knot follows a shaped seam.
        A sparse interval map leaves one span between explicitly drawn support rows.
        """
        if any(isinstance(stop, np.ndarray) and stop.ndim for stop in knots):
            knots = np.stack(np.broadcast_arrays(*knots))
        if isinstance(divisions, dict):
            divisions = [divisions.get(i, 1) for i in range(len(knots) - 1)]
        if not len(knots) or any(n < 1 for n in divisions):
            raise ValueError("Every interval needs at least one division")
        intervals = zip(pairwise(knots), divisions, strict=True)
        sections = [np.linspace(a, b, n + 1)[:-1] for (a, b), n in intervals]
        return np.concatenate([*sections, np.asarray(knots[-1:], float)])


    def matched_edges(low, high, offsets: Sequence[float], inset: float, count: int) -> F64:
        """Cut symmetric support courses in metres, or fractions on a unit pattern.
        A vector of limits represents two shaped edges, one height per column.
        """
        low, high = np.broadcast_arrays(np.asarray(low, float), np.asarray(high, float))
        ends = np.asarray(offsets, float).reshape((-1,) + (1,) * low.ndim)
        body = np.linspace(low + inset, high - inset, count)
        return np.concatenate([low + ends, body, high - ends[::-1]])


    def supported_half(stops: Sequence[float], gap: float, precision: int) -> F64:
        """Fill gaps between support columns and reflect the half-turn without duplicating the poles."""
        stops = np.unique(np.round(stops, precision))
        n = [math.ceil((b - a) / gap) for a, b in pairwise(stops)]
        half = stations(stops, n)
        return np.concatenate([half, -half[-2:0:-1]])


    def hem_courses(distance: F64, old_u: F64, old_v: F64, u: F64, bindings: F64, count: int, room: float):
        """Fit hem offsets against the painted distances, then interpolate the interior rows above them."""
        field = top_cloth.columns(distance, old_u, u)
        tied, scale = top_cloth.isorows(field, old_v, bindings[::-1], room)
        rows = np.concatenate([np.linspace(0., 1., count)[:-1, None] * tied[:1], tied])
        measured = np.stack([np.interp(rows[:, i], old_v, field[:, i]) for i in range(len(u))], 1)
        return rows, measured, scale


    def worked_face(ps, u, v, distance, paint, border, *, closed, out, folds, ease, on, edge=None, side_gain=1.):
        """Scale painted folds by row width; fade them into the embroidery, then turn the UV seam."""
        along = np.roll(ps, -1, 1) - ps if closed else np.diff(ps, axis=1)
        width = np.linalg.norm(along, axis=2).sum(1, keepdims=True) / paint.mx
        us = np.broadcast_to(u, v.shape)
        f = top_cloth.drape(paint, us, 1 - v, *folds, su=width)
        minimum, start, end = ease
        f = f * (minimum + (1 - minimum) * ss(start, end, distance)) * side_gain
        height = border.height_at(distance, on)
        if edge is not None:
            height = np.maximum(height, edge)
        n = gnorm(ps, closed) * out
        face = ps + n * (f + height)[..., None]
        if closed:
            us = np.concatenate([us, us[:, :1] + 1], axis=1)
            v = np.concatenate([v, v[:, :1]], axis=1)
        return face, n, np.stack([us, 1 - v], -1)


    def chain_weights(chain_w, chains, along, *, base=None, mix=None, across=None, smooth=False):
        """Bind a pendant to a single chain, or hand off a seam to adjacent chains.
        Across is measured in chain intervals. Mix is the share taken from the backing layer.
        """
        weights = {} if base is None else {b: w * (1 - mix) for b, w in base.items()}
        if len(chains) == 1:
            for bone, indices, w in chain_w(chains[0], along):
                weights[bone] = np.zeros(len(along))
                weights[bone][indices] = w if mix is None else w * mix[indices]
            return weights
        if not chains or across is None or mix is None:
            raise ValueError("A multi-chain seam needs lateral coordinates and a hand-off mask")
        i = np.clip(np.floor(across).astype(int), 0, len(chains) - 2)
        f = across - i
        if smooth:
            f = f * f * (3 - 2 * f)
        for k, name in enumerate(chains):
            share = np.where(i == k, 1 - f, 0) + np.where(i + 1 == k, f, 0)
            for bone, indices, w in chain_w(name, along):
                weights.setdefault(bone, np.zeros(len(along)))[indices] += w * share[indices] * mix[indices]
        return weights


    def normal_at(surface, u, v, du: float, dv: float, *, out: int = 1) -> F64:
        """Sample both directions independently; circular and open charts can have opposite winding."""
        across = surface(u + du, v) - surface(u - du, v)
        along = surface(u, v + dv) - surface(u, v - dv)
        return unit(out * np.cross(across, along))


    def _arc(grid: F64, axis: int) -> F64:
        delta = np.linalg.norm(np.diff(grid, axis=axis), axis=2)
        zero = np.zeros_like(np.take(delta, [0], axis=axis))
        return np.concatenate([zero, np.cumsum(delta, axis=axis)], axis=axis)


    class Panel:
        """A single cut, including its UV seam and physical distances on the unrolled face.
        A periodic chart has an extra UV column, never an extra vertex column.
        """

        def __init__(self, points: F64, closed: bool, *, equal_turn: bool, epsilon: float) -> None:
            self.points, self.closed = points, closed
            self.length = _arc(points, 0)
            self.edge = np.minimum(self.length, self.length[-1] - self.length)
            v = self._join(self.length / np.maximum(self.length[-1], epsilon))
            if equal_turn:
                u = np.broadcast_to(np.linspace(0., 1., v.shape[1]), v.shape)
            else:
                arc = _arc(self._join(points), 1)
                u = arc / np.maximum(arc[:, -1:], epsilon)
            self.uv = np.stack((u, v), axis=-1)

        def _join(self, field: F64) -> F64:
            return np.concatenate([field, field[:, :1]], axis=1) if self.closed else field

        def cells(self, field: F64) -> F64:
            """Average corner values on the same quads used by the outer cloth."""
            a = self._join(field)
            return .25 * (a[1:, 1:] + a[:-1, 1:] + a[1:, :-1] + a[:-1, :-1])

        def hem(self, lip, cords, *, distance=None, piping=None, stitches=None) -> F64:
            """Lay cords on the turned lip and space pick stitches along the actual cloth grain."""
            d = self.edge if distance is None else distance
            height = top_cloth.bands(d, cords)
            if piping is not None:
                height = np.maximum(height, top_cloth.cord(*piping))
            height = top_cloth.lip(d, *lip) + height
            if stitches is not None:
                count, rise, centre, width = stitches
                along = self.uv[:, :self.points.shape[1], 0]
                picks = (.5 + .5 * np.cos(2 * np.pi * count * along)) ** 2
                height += rise * picks * top_relief.ridge(d, centre, width)
            return height

        def sew(self, thickness, relief, outer, lining: int, welt: int, *, normals=None):
            """Retain a one-to-one lining. Interior, exterior, and rolled edge may all use different dyes."""
            shell = top_relief.cloth(self.points, thickness, cu=self.closed, uv=self.uv, ns=normals, up=relief, c=1)
            rows, cols = self.points.shape[:2]
            indices = np.where(shell.m == 1, lining, welt)
            indices[shell.m == 0] = np.broadcast_to(outer, (rows - 1, cols - 1 + self.closed)).ravel()
            return shell, indices

        def open_seam(self, shell: top_relief.Cloth, ids: Ints, seam: Ints, welt: int):
            """Open a strip one quad wide in both plies and bind its perimeter, preserving the tips.
            The seam is a run of exterior face indices along the same column.
            """
            rows, cols = self.points.shape[:2]
            stride = cols - 1 + self.closed
            count = (rows - 1) * stride
            if not len(seam) or np.any(np.diff(seam) != stride) or seam[0] < 0 or seam[-1] >= count:
                raise ValueError("Expected a continuous seam on the outer face")
            strip = np.asarray(shell.f[:count])[seam]
            left, right = strip[:, 0], strip[:, 1]
            rim = np.r_[left[0], right, strip[-1, 2:4], left[:0:-1]]
            following = np.roll(rim, -1)
            back = rows * cols
            wall = np.stack((rim, following, following + back, rim + back), axis=-1)
            keep = np.ones(len(shell.f), bool)
            keep[np.r_[seam, count + seam]] = False
            faces = np.vstack((np.asarray(shell.f)[keep], wall))
            s = np.linspace(0., 1., len(rim) + 1)
            u = np.stack((s[:-1], s[1:], s[1:], s[:-1]), axis=-1)
            binding = np.stack((u, np.broadcast_to([0., 0., 1., 1.], u.shape)), axis=-1)
            uv = np.concatenate((shell.u.reshape(-1, 4, 2)[keep], binding)).reshape(-1, 2)
            return faces, uv, np.concatenate((ids[keep], np.full(len(wall), welt, int)))
