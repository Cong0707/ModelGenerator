"""Local polyharmonic interpolation with affine precision, independent of rig topology."""
from __future__ import annotations

from typing import final
import numpy as np
from scipy.spatial import cKDTree
from .kinds import F32, F64, Ints

@final
class Carry:
    """moves the shapes of one net to another net of the same garment. Smooth interpolation (local radial functions
    that keep every linear field) between the old points around each new one: with plain nearest neighbours a finer net
    shows the old one as steps"""

    def __init__(self, old: F64, new: F32, k: int = 32) -> None:
        if k<4 or k>len(old) or not len(new):
            raise ValueError("校正邻域需要至少4个源点和有效目标点")
        d, near = cKDTree(old).query(new, k=k)
        self.near: Ints = near
        self.count: int = len(old)
        self.far: float = float(d[:, 0].max())
        self.share: F32 = np.empty((len(new), k, 1), np.float32)
        for a in range(0, len(new), 1000):
            i = near[a : a + 1000]
            c = new[a : a + 1000, None]
            h = d[a : a + 1000, -1][:, None, None] + 1e-9
            x = (old[i] - c) / h  # the new point is the origin
            m = len(i)
            left = np.zeros((m, k + 4, k + 4))
            left[:, :k, :k] = -np.linalg.norm(x[:, :, None] - x[:, None], axis=-1)
            left[:, :k, :k] += np.eye(k) * 0.01
            left[:, :k, k] = left[:, k, :k] = 1
            left[:, :k, k + 1 :] = x
            left[:, k + 1 :, :k] = x.transpose(0, 2, 1)
            left[:, k + 1 :, k + 1 :] -= np.eye(3) * 1e-6  # neighbours in one plane
            right = np.zeros((m, k + 4, 1))
            right[:, :k, 0] = -np.linalg.norm(x, axis=-1)
            right[:, k] = 1
            self.share[a : a + 1000] = np.linalg.solve(left, right)[:, :k]

    def __call__(self, i: Ints, d: Ints) -> F32:
        full = np.zeros((self.count, 3), np.float32)
        full[i] = d
        return (full[self.near] * self.share).sum(1)
