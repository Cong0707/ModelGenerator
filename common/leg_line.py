"""下肢的纵向导轨（米）。打版、蒙皮、围度和实网使用同一条骨轴。"""
from __future__ import annotations

import numpy as np


def femur(z, hip, knee, shape):
    """膝→股骨头的自然外弓；前弓峰略靠近膝盖，两个骨端均无偏移。"""
    t = np.clip((z - knee[2]) / (hip[2] - knee[2]), 0., 1.)
    arc = 4.*t*(1.-t)
    x = knee[0] + (hip[0]-knee[0])*t + shape["bow"]*arc
    y = knee[1] + (hip[1]-knee[1])*t - shape["forward"]*arc*(1.25-.5*t)
    # 二次弧精确通过三个围度站：膝上、肌腹、股根。
    a, b = shape["knee"], shape["root"]
    radius = a + (b-a)*t + (shape["middle"] - .5*(a+b))*arc
    return x, y, radius, t


def thigh(z, columns, sign, hip, knee, shape):
    """股直肌、内外侧肌和腘绳肌各有独立的峰高与方向；不分离缩放两条直径。"""
    x, y, radius, t = femur(z[:, None], hip, knee, shape)
    angle = np.arange(columns) * (2.*np.pi / columns)
    outer, front = np.cos(angle), -np.sin(angle)

    def belly(at, length, direction):
        return np.exp(-((t-at)/length)**2) * np.maximum(direction, 0.)**5

    radius = (radius + .0012*belly(.41, .30, front) + .0009*belly(.54, .27, -front)
              + .0010*belly(.37, .27, .94*outer+.34*front)
              + .0014*belly(.16, .12, -.81*outer+.58*front))
    return np.stack((sign*(x + radius*outer), y - radius*front,
                     np.broadcast_to(z[:, None], (len(z), columns))), axis=-1)
