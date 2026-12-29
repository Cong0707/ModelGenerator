"""Double-sided trims over moving frames and periodic collars over a surface grid.

Open trims follow a chain ring by ring. Collars turn around a support instead,
so the outer/lining seam runs lengthwise and the end join wraps the rows.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .kinds import F64, Ints
from .petal import Part, outward
from .ribbon_surface import RibbonFrame, mitre
from .sweep import Faces, ring_skin
from .top_geo import ss, unit


type UV = tuple[float, float]


def strip(
    frame: RibbonFrame, half_width: F64, wave: Callable[[F64, F64], F64], *, columns: int,
    thickness: float, hem: tuple[float, float], gutter: float, skew: float = 0.0, notch: float = 0.0,
) -> tuple[F64, Faces, F64, Ints]:
    """Cut a raised strip, fold the lining back and close both ends with paired quads.

    Each side has half of the atlas. End quads borrow the outside UV, not the
    lining UV; the selvages share an edge but not its surrounding texels.
    """
    n = len(frame.center)
    u = np.linspace(-1, 1, columns)
    t = np.linspace(0, 1, n)
    across, bias, point = mitre(u, half_width[:, None], skew, notch)
    relief = wave(u[None], t[:, None])
    middle = frame.surface(across, relief, (bias + point)[None] * ss(*hem, t)[:, None])
    offset = frame.normal[:, None] * thickness / 2
    grid = np.concatenate([middle + offset, (middle - offset)[:, ::-1]], 1)
    m = columns * 2
    rings = np.repeat(np.arange(n), m)
    # Use the common wrapped quad rows; replace the two polygon caps by a hem.
    shell, _ = ring_skin(t, m)
    faces = shell[:-2]
    width = (u + 1) / 4 * (1 - 4 * gutter)
    transverse = np.r_[width + gutter, 0.5 + gutter + width[::-1]]
    sides = np.asarray(faces).ravel()
    wall_uv = np.stack([transverse[sides % m], t[rings[sides]]], 1)
    caps: list[UV] = []
    for row in (0, n - 1):
        base = row * m
        for j in range(columns - 1):
            face = (base + j, base + j + 1, base + m - 2 - j, base + m - 1 - j)
            hem_uv = [(transverse[i], t[row]) for i in (j, j + 1, j + 1, j)]
            faces.append(face if row else face[::-1])
            caps.extend(hem_uv if row else hem_uv[::-1])
    vertices, faces, uv = outward(grid.reshape(-1, 3), faces, np.concatenate([wall_uv, np.asarray(caps)]))
    return vertices, faces, uv, rings


def turned_frame(
    start: F64, axis: F64, out: F64, up: F64, angle: F64, reach: F64, lift: F64, drop: F64,
) -> RibbonFrame:
    """Follow a folded loop using its local tangent rather than its straight cut axis.

    The two runs can turn by different amounts. Keep the transverse vector in
    the original cut plane and preserve compression through the bend.
    """
    side = unit(np.cross(axis, out) * np.cos(angle)[:, None] + out * np.sin(angle)[:, None])
    face = np.cross(side, axis)
    face *= np.sign(face @ out)[:, None]
    center = start + axis * reach[:, None] + face * lift[:, None] + up * drop[:, None]
    tangent = unit(np.gradient(center, axis=0))
    return RibbonFrame(center, side, np.cross(side, tangent), tangent)


def collar(
    grid: F64, outward_hint: F64, thickness: float, *, u: F64, v: F64, lining: UV, seam: UV,
) -> Part:
    """Thicken a periodic outside grid inwards. Duplicate the V boundary in UV only."""
    rows, cols = grid.shape[:2]
    normal = unit(np.cross(np.roll(grid, -1, 0) - np.roll(grid, 1, 0), np.gradient(grid, axis=1)))
    normal *= np.sign((normal[0, cols // 2] * outward_hint).sum())
    vertices = np.concatenate([grid, grid - normal * thickness]).reshape(-1, 3)
    count = rows * cols
    faces: Faces = []
    uv: list[UV] = []
    for i in range(rows):
        a, b = i * cols, (i + 1) % rows * cols
        for j in range(cols - 1):
            x, y = a + j, b + j
            faces.append((x, y, y + 1, x + 1))
            uv.extend(((u[j], v[i]), (u[j], v[i + 1]), (u[j + 1], v[i + 1]), (u[j + 1], v[i])))
            faces.append((x + count, x + count + 1, y + count + 1, y + count))
            uv.extend([lining] * 4)
        for j in (0, cols - 1):
            face = (a + j, a + count + j, b + count + j, b + j)
            faces.append(face[::-1] if j else face)
            uv.extend([seam] * 4)
    return outward(vertices, faces, np.array(uv))
