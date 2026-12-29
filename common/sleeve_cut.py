"""Swept sleeve cuts, gather placement and folded edges. No rig or material ownership."""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    from collections.abc import Iterable, Sequence
    from typing import NamedTuple

    import numpy as np
    from scipy.interpolate import CubicSpline, PchipInterpolator

    from common import top_relief
    from common.kinds import F64
    from common.top_geo import TAU, Folds, Groove, ss, unit


    class Section(NamedTuple):
        """Front is angle zero. Side includes the handedness of the cutting chart."""

        centre: F64
        axis: F64
        side: F64
        front: F64

        @classmethod
        def straight(cls, centre: F64, span: F64, sign: int, *, fractional: bool = False) -> Section:
            axis = unit(span)
            # Preserve the measured run on the original axis; orthogonalise the section independently.
            a = unit(axis)
            across = unit(np.cross(a, (0., -1., 0.)))
            bad = np.linalg.norm(across, axis=-1, keepdims=True) < 1.e-5
            if np.any(bad):
                across = np.where(bad, unit(np.cross(a, (1., 0., 0.))), across)
            return cls(centre, span if fractional else axis, -sign * across, unit(np.cross(across, a)))

        def radial(self, angle: F64) -> F64:
            return np.cos(angle)[..., None] * self.front + np.sin(angle)[..., None] * self.side

        def point(self, angle: F64, radius, *, depth=None, run=None) -> F64:
            """A circular cut uses a radial distance; an oval scales the two axes separately."""
            c = self.centre if run is None else self.centre + np.asarray(run)[..., None] * self.axis
            if depth is None:
                return c + np.asarray(radius)[..., None] * self.radial(angle)
            return c + self.side * (radius * np.sin(angle))[..., None] + self.front * (depth * np.cos(angle))[..., None]


    def turns(count: int, sign: int) -> F64:
        """Opposite seam directions on mirrored patterns, without a duplicate closing column."""
        return -sign * np.arange(count)[None, :] * (TAU / count)


    def flutes(angle, progress, count, drift, warp, *, power=None):
        """A travelling fold with periodic phase modulation. Rounded crests compress the valleys."""
        frequency, amplitude = warp
        modulation = amplitude * np.sin(frequency * angle)
        if power is None:
            return np.cos(count * angle + modulation + drift * progress)
        return (.5 + .5 * np.cos(count * angle + drift * progress + modulation)) ** power


    def elbow_draw(angle, fold, *, softness, intake, release):
        """Smooth inside dart with a separately controlled allowance over the elbow cap."""
        bend = np.cos(angle - fold)
        notch = .5 * (bend + np.sqrt(bend * bend + softness))
        return intake * notch - release * (notch - bend) ** 2


    class Loft:
        """Five columns: centreline, half-width, half-depth. Include changes in
        width in the parameter so gathered ends retain their support courses."""

        def __init__(self, knots: F64, width_weight: float) -> None:
            p = np.asarray(knots, float)
            chord = np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1)
            arc = np.r_[0., np.cumsum(chord + width_weight * np.abs(np.diff(p[:, 3])))]
            self.length = arc[-1]
            self.end_width = p[-1, 3]
            t = arc / self.length
            self.profile = PchipInterpolator(t, p[:, 3:])
            self.path = CubicSpline(t, p[:, :3])

        def point(self, angle, t, ease=0.) -> F64:
            angle, t = np.broadcast_arrays(np.asarray(angle, float), np.asarray(t, float))
            axis = unit(self.path(t, 1))
            ref = np.array([0., 1., 0.])
            back = unit(ref - axis * (axis @ ref)[..., None])
            ring = Section(self.path(t), axis, np.cross(axis, back), -back)
            profile = self.profile(t)
            return ring.point(angle, profile[..., 0] + ease, depth=profile[..., 1] + ease)

        def rim(self, t: float, ease: float, count: int, probe: float):
            """Closed guide including the repeated endpoint needed by a gathered border."""
            angle = np.linspace(0., TAU, count + 1)
            points = self.point(angle, t, ease)
            axis = np.broadcast_to(unit(self.path(t, 1)), points.shape)
            radial = unit(self.point(angle, t, probe) - self.point(angle, t))
            out = unit(radial - axis * (radial * axis).sum(1)[:, None])
            return angle, points, axis, out

        def return_to(self, other: Loft, angle, t, radius, rise, press, follow) -> F64:
            """Turn the cloth back under itself as one sleeve seats on another.
            First bring the free end onto the landing radius, then pivot into the next frame.
            """
            axis = unit(self.path(1., 1))
            gap = (other.path(0.) - self.path(t)) @ axis
            width = self.end_width
            delta = (radius + width - self.profile(t)[..., 0]) * press
            cloth = self.point(angle, t, delta) - axis * ((rise - gap) * press)[..., None]
            seat = other.point(angle, 0., radius) - unit(other.path(0., 1)) * rise[..., None]
            return cloth + (seat - cloth) * follow[..., None]


    class GatherDraft:
        """Build the same ordered grooves for painting and for displacement.
        Draw one centre and all its dimensions before advancing to the next.
        Fixed widths consume no random variates; adjacent rows can share a phase.
        """

        def __init__(self, seed: int, period: float | None = None) -> None:
            self.rng = np.random.default_rng(seed)
            self.folds = Folds([], period)

        def spaced(self, count: int, jitter: float, *, phase=None, shift=0.) -> Iterable[float]:
            if phase is None:
                phase = self.rng.uniform(0., 1.)
            if self.folds.p is None:
                raise ValueError("Even gathers need a circumference")
            for i in range(count):
                yield (i + phase + shift + self.rng.uniform(-jitter, jitter)) * self.folds.p / count

        def walk(self, start, stop, pitch, *, jitter, width, tip, depth, held, slant) -> None:
            """March along an open gathering seam, drawing a separate width and length before each mark."""
            if pitch[0] <= 0 or pitch[1] < pitch[0]:
                raise ValueError("Gather pitch must advance along the seam")
            u = start
            while u < stop:
                w, end = self.rng.uniform(*width), self.rng.uniform(*tip)
                x = u + self.rng.normal(0., jitter)
                self.folds.it.append(Groove(x, w, self.rng.uniform(*depth), end, held,
                                            sl=self.rng.uniform(-slant, slant)))
                u += self.rng.uniform(*pitch)

        def row(self, centres: Iterable[float] | int, width, depth, tip, held, slant, *, crest, mark=0, end=None):
            if isinstance(centres, int):
                if self.folds.p is None:
                    raise ValueError("Scattered gathers need a circumference")
                centres = (self.rng.uniform(0., self.folds.p) for _ in range(centres))
            for u in centres:
                w = self.rng.uniform(*width) if isinstance(width, tuple) else width
                self.folds.it.append(Groove(u=u, w=w, d=self.rng.uniform(*depth), v0=self.rng.uniform(*tip),
                                           v1=held, v2=end, sl=self.rng.uniform(-slant, slant), cr=crest, big=mark))


    def puckers(u, t, anchors, period, *, seed, separation, pitch, jitter, tip, stop, power):
        """Interleave smaller rounded folds between the marked grooves, including the wrap gap."""
        rng = np.random.default_rng(seed)
        if not len(anchors) or period <= 0 or pitch <= 0 or not 0 <= jitter < .5:
            raise ValueError("Expected anchors, positive pitch and period, and ordered pleat offsets")
        marks = np.sort(np.asarray(anchors, float) % period)
        marks = marks[np.append(True, np.diff(marks) > separation)]
        edges = []
        for a, b in zip(marks, np.append(marks[1:], marks[0] + period)):
            count = max(1, round((b - a) / pitch))
            edges.append(a)
            for i in range(1, count):
                edges.append(a + (b - a) * (i + jitter * rng.uniform(-1., 1.)) / count)
        knots = np.array([*edges, edges[0] + period])
        x = (u - edges[0]) % period + edges[0]
        k = np.clip(np.searchsorted(knots, x, "right") - 1, 0, len(edges) - 1)
        local = 2 * (x - knots[k]) / (knots[k + 1] - knots[k]) - 1
        start = rng.uniform(tip[0], tip[1], len(edges))[k]
        return (np.cos(local * np.pi / 2) ** power - 1) * ss(0., 1., (t - start) / (stop - start))


    class TurnedEdge:
        """A ruffled strip with a rolled lip, stitching and optional hidden seat rows."""

        def __init__(self, length, turn, seam, rows, scale, *, heights, inserts: Sequence[float] = ()) -> None:
            v, hem, line = top_relief.hem_rows(length, turn, seam, rows, scale)
            self.inserts = np.asarray(inserts, float)
            lead = np.zeros(len(inserts))
            self.rows = np.concatenate([lead, v])
            self.rise = np.concatenate([lead, heights[0] * hem + heights[1] * line])[:, None]

        def sew(self, points, phase, axis, thickness, *, repeats, out, step, ring):
            if len(self.inserts):
                points[:len(self.inserts)] += axis * self.inserts[:, None, None]
            turns = np.append(phase, phase[-1] + phase[1] - phase[0])
            uv = np.stack(np.meshgrid(turns / repeats, 1 - self.rows), -1)
            return top_relief.cloth(points, thickness, out, cu=True, uv=uv, up=self.rise, c=step, ring=ring)
