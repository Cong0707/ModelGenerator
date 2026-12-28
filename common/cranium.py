"""局部头壳与耳廓参数。锚点和颅骨截面从当前头型读取，+X 为本人左侧。"""
from __future__ import annotations

import numpy as np

from . import design
from .catmull import smoothstep as ease


def warp(points, params, *, ear=False):
    p = np.array(points, dtype=float, order="C", copy=True)
    if not len(p) or not params.cranium:
        return p
    head = design.section("head")
    a, b, c = head["ear"]["anchor"]
    if ear:
        # 绕贴头端转动，耳垂、耳屏、耳轮与后壁共用同一个支点。
        sign = np.sign(p[:, 0])
        size = 1. + .21 * params.ear_size
        angle = np.radians(13. * params.ear_flare)
        x, y = (np.abs(p[:, 0]) - a) * size, (p[:, 1] - b) * size
        p[:, 0] = sign * (a + x * np.cos(angle) + y * np.sin(angle))
        p[:, 1] = b + y * np.cos(angle) - x * np.sin(angle)
        p[:, 2] = c + (p[:, 2] - c) * size
    x, y, z = p.T
    top = head["crown"][-1] - head["crown"][0]
    band = ease(c - .064, c + .024, z)
    temple = ease(-.054, b, y)
    back = ease(b - .015, b + .073, y)
    roundness = params.skull_roundness
    roof = ease(c + .022, top - .009, z)
    x *= 1. + band * (.089 * params.skull_width * (.58 + .42 * temple) + .053 * roundness * roof)
    y += (y - b) * band * (.119 * params.skull_depth * back + .046 * roundness * roof)
    z += roundness * roof * (.0035 - .0035 * ease(.01, .081, np.hypot(x, y - b)))
    return p
