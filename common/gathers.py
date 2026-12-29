"""Flounces with independent pleat spacing, grain sampling and lengthwise release."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from common.kinds import F64
from common.pleating import fold_columns, fold_spans, gather_profile


class AngleTable:
    """Optional two-axis interpolant of the same arc integral, sampled in degrees."""
    def __init__(self, low: float, high: float, step: float, samples: int) -> None:
        self.low, self.high, self.step = low, high, step
        phase = np.linspace(0., 1., samples)
        angles = low + np.arange(int(np.ceil((high - low) / step)) + 1) * step
        self.table = np.array([gather_profile(np.deg2rad(angle), phase) for angle in angles])

    def sample(self, angles: F64, phase: F64) -> tuple[F64, F64]:
        rows, _, cols = self.table.shape
        x = (np.clip(angles, self.low, self.high) - self.low) / self.step
        y = np.clip(phase, 0., 1.) * (cols - 1)
        i, j = np.minimum(x.astype(int), rows - 2), np.minimum(y.astype(int), cols - 2)
        a, b = x - i, y - j

        def at(tab: F64) -> F64:
            p = tab[i, j] * (1 - b) + tab[i, j + 1] * b
            q = tab[i + 1, j] * (1 - b) + tab[i + 1, j + 1] * b
            return p * (1 - a) + q * a

        return at(self.table[:, 0]), at(self.table[:, 1])


@dataclass(frozen=True, slots=True)
class Frill:
    """Rows from anchor to hem, columns along the grain."""
    points: F64
    angle: F64
    height: F64


class Gathers:
    """Angular paper pattern. Closing repeats sample zero one full turn later.

    The continuous phase convention keeps tiny subfolds and their swaying
    release in register. Discrete pleats instead have identical phase samples.
    """
    def __init__(self, edges: F64, divisions: int, peaks: F64, *, root: float, power: float,
                 shear: F64 | None = None, endpoint: bool = False, continuous: bool = False,
                 table: AngleTable | None = None) -> None:
        n = len(peaks)
        if len(edges) != n + 1 or np.any(np.diff(edges) <= 0):
            raise ValueError("Expected one increasing interval per fold")
        index, phase = fold_columns(n, divisions, endpoint=endpoint)
        if continuous:
            self.grain = np.arange(len(index)) / divisions
            phase = self.grain - index
        else:
            self.grain = index + phase
        self.fold, self.phase = index % n, phase
        self.start, self.width = fold_spans(edges, index, period=2 * np.pi if endpoint else None)
        self.root, self.power, self.peaks = root, power, peaks
        self.shear, self.table = shear, table

    def smooth(self, centres: F64) -> F64:
        """Interpolate one value per fold centre across the axial seam."""
        n = len(self.peaks)
        return np.interp((self.grain - .5) % n, np.arange(-1, n + 1),
                         np.concatenate((centres[-1:], centres, centres[:1])))

    def profile(self, peaks: F64) -> tuple[F64, F64]:
        if self.table is not None:
            return self.table.sample(peaks[self.fold], self.phase)
        x, y = np.empty_like(self.phase), np.empty_like(self.phase)
        for i, angle in enumerate(peaks):
            picked = self.fold == i
            x[picked], y[picked] = gather_profile(np.radians(angle), self.phase[picked])
        return x, y

    def loft(self, rows: F64, section: Callable[[float, F64, F64], tuple[F64, F64]],
             surface: Callable[[F64, F64, F64], F64]) -> Frill:
        """Resolve the folds once per row, then let the pattern set height and relief.

        Do not sort by angle: a turned pleat may double back on itself.
        """
        angles = np.empty((len(rows), len(self.fold)))
        heights = np.empty_like(angles)
        grid = np.empty((*angles.shape, 3))
        for i, row in enumerate(rows):
            v = float(row)
            x, y = self.profile(self.root + (self.peaks - self.root) * v**self.power)
            if self.shear is not None:
                x = x + self.shear[self.fold] * y * v
            angles[i] = self.start + self.width * x
            heights[i], offset = section(v, angles[i], y)
            grid[i] = surface(angles[i], heights[i], offset)
        return Frill(grid, angles, heights)
