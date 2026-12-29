"""Cords, crossed lacing and wire loops carried by a cutting surface."""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    import numpy as np
    from scipy.interpolate import CubicSpline, PchipInterpolator

    from common.kinds import F64
    from common.top_geo import TAU, Mesh, arc_param, lengths, ngon, resample, ringlet, tube, unit
    from common.top_relief import outward


    def crossings(t, start, run, width, *, base, peaks, spread, reverse=False, recess=0.):
        """Two diagonals in pattern coordinates, with independent over/under heights.
        Width is either a half-span or a pair of half-spans for a tapered opening.
        """
        if isinstance(width, tuple):
            across = -width[0] + (width[0] + width[1]) * t
        else:
            across = width * (2 * t - 1)
        along = start + run * t
        crest = np.exp(-(((t - .5) / spread) ** 2))
        for sign, height in zip((1, -1), peaks[::-1] if reverse else peaks, strict=True):
            yield sign * across, along, base + height * crest - recess


    def eyelet(mesh: Mesh, centre, normal, radius, wire, segments, sides, skin, *, rigid, mirror=False):
        """Press a ring into the surface. A rigid setting takes its weights at the centre."""
        v, f, uv = outward(*ringlet(centre, normal, radius, wire, segments, sides))
        samples = np.repeat(centre[None], len(v), 0) if rigid else v
        mesh.add(v, f, skin(samples), uv, mirror=mirror)


    class Oval:
        """A wire outline in two local axes. Angular sampling suits a bail; equal
        chord lengths keep the section density even on elongated chain links."""

        def __init__(self, a, b, count, *, powers=None, samples=None):
            if powers is None and samples is None:
                x, y = np.asarray(ngon(count)).T
                self.angle = np.arange(count) * TAU / count
            else:
                if powers is None:
                    powers = (1., 1.)

                def profile(t):
                    c, s = np.cos(t), np.sin(t)
                    x = c if powers[0] == 1 else np.sign(c) * np.abs(c) ** powers[0]
                    y = s if powers[1] == 1 else np.sign(s) * np.abs(s) ** powers[1]
                    return x, y

                if samples is None:
                    self.angle = np.arange(count) * TAU / count
                else:
                    fine = np.linspace(0., TAU, samples)
                    x, y = profile(fine)
                    arc = lengths(np.stack([a * x, b * y], 1))
                    self.angle = np.interp(np.arange(count) / count * float(arc[-1]), arc, fine)
                x, y = profile(self.angle)
            self.x, self.y = (a * x)[:, None], (b * y)[:, None]

        def wire(self, centre, first, second, up, gauge, sides, *, turn_out=True):
            path = centre + first * self.x + second * self.y
            section = tube(path, ngon(sides), gauge, up=up, closed=True)
            return outward(*section) if turn_out else section


    class CordPath:
        """Surface frame for couched piping or free-running cord, with UV in turns of thread."""

        def __init__(self, points: F64, normals: F64, *, round_section=False):
            self.points = points
            tangent = unit(np.gradient(points, axis=0))
            if round_section:
                self.sides = unit(np.cross(tangent, normals))
                self.normals = np.cross(self.sides, tangent)
            else:
                self.normals = unit(normals)
                self.sides = np.cross(tangent, self.normals)

        @classmethod
        def lace(cls, surface, x, t, offset, phase: F64) -> CordPath:
            """Sample the raised path at even arc length and the support normals in pattern space."""
            g, k = phase, np.linspace(0., 1., len(x))
            centres = resample(surface(x, t, offset)[0], len(g))
            normals = surface(np.interp(g, k, x), np.interp(g, k, t))[1]
            return cls(centres, normals, round_section=True)

        def shift(self, side, up) -> CordPath:
            centres = self.points + self.sides * np.asarray(side, float).reshape(-1, 1) + self.normals * up
            return CordPath(centres, self.normals)

        def sample(self, pitch: float, least: int) -> CordPath:
            u = arc_param(self.points)
            length = np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum()
            t = np.linspace(0., 1., max(least, int(length / pitch)))
            return CordPath(CubicSpline(u, self.points)(t), PchipInterpolator(u, self.normals)(t))

        def spans(self, mask, *, least: int, end, overlap, floor, power):
            """Crop to visible runs. Fade exposed ends and hidden ends at independent rates."""
            edges = np.flatnonzero(np.diff(np.array([0, *mask.astype(int), 0]))).tolist()
            for i, j in zip(edges[::2], edges[1::2]):
                if j - i < least:
                    continue
                k = np.arange(j - i)
                left, right = overlap if i else end, overlap if j < len(mask) else end
                taper = np.minimum(1, np.minimum(k / left, k[::-1] / right))
                yield CordPath(self.points[i:j], self.normals[i:j]), floor + (1 - floor) * taper**power

        def sew(self, mesh: Mesh, profile, radius, height, pitch, skin, *, mirror=False, shade=None, carry=False):
            """Flat trim follows individual vertices; free cord carries a section on its centreline."""
            v, f, uv = tube(self.points, profile, radius, height, frame=(self.sides, self.normals))
            uv[:, 1] *= np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum() / pitch
            if carry:
                v, f, uv = outward(v, f, uv)
            samples = np.repeat(self.points, len(profile), 0) if carry else v
            ink = None if shade is None else np.repeat(shade, len(profile))
            mesh.add(v, f, skin(samples), uv, mirror=mirror, dk=ink)
