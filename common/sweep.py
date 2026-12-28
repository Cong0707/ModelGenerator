"""Physical sweep primitives also used by production rigs. No scene dependency."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import numpy as np
from .kinds import F64, Floats, Row

type Faces = list[tuple[int, ...]]
type Surface = Callable[[F64, F64], tuple[Floats, Floats, Floats]]

def frames(p: Floats | Sequence[Row], up: Row = (0, -1, 0)) -> tuple[F64, F64, F64]:
    """Rotation-minimising frames: tangent, side, normal per point. `up` picks the first normal."""
    ps = np.asarray(p, float)
    ts: F64 = np.gradient(ps, axis=0)
    ts /= np.linalg.norm(ts, axis=1, keepdims=True) + 1e-12
    n: F64 = np.asarray(up, float)
    n = n - ts[0] * n.dot(ts[0])
    n /= np.linalg.norm(n) + 1e-12
    ns = [n]
    for i in range(1, len(ps)):
        n = ns[-1] - ts[i] * ns[-1].dot(ts[i])
        ns.append(n / (np.linalg.norm(n) + 1e-12))
    nn = np.array(ns)
    return ts, np.cross(ts, nn), nn

def sweep(
    p: Floats | Sequence[Row],
    section: Sequence[tuple[float, float]],
    width: float | Row,
    thick: float | Row | None = None,
    up: Row = (0, -1, 0),
    cap: bool = True,
    twist: F64 | None = None,
) -> tuple[F64, Faces, F64, F64]:
    """Loft a closed 2D section [(x,y)...] along path p. width/thick: per-point scale of section x / y.
    Returns vertices, faces, uv, u where uv=(around, along) and u = 0..1 along the path (feed u to ctx.chain_w)."""
    ps = np.asarray(p, float)
    n = len(ps)
    _t, sd, nn = frames(ps, up)
    sec = np.asarray(section, float)
    m = len(sec)
    w = np.broadcast_to(np.asarray(width, float), (n,))
    h = np.broadcast_to(np.asarray(thick if thick is not None else width, float), (n,))
    if twist is not None:
        c, s_ = np.cos(twist)[:, None], np.sin(twist)[:, None]
        sd, nn = sd * c + nn * s_, nn * c - sd * s_
    v = (
        ps[:, None]
        + sd[:, None] * (sec[None, :, 0:1] * w[:, None, None])
        + nn[:, None] * (sec[None, :, 1:2] * h[:, None, None])
    ).reshape(-1, 3)
    fs: Faces = [
        (i * m + k, i * m + (k + 1) % m, (i + 1) * m + (k + 1) % m, (i + 1) * m + k)
        for i in range(n - 1)
        for k in range(m)
    ]
    if cap:
        fs += [tuple(range(m))[::-1], tuple((n - 1) * m + k for k in range(m))]
    ls = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))]
    ls /= ls[-1] + 1e-12
    u = np.repeat(ls, m)
    uv = np.stack([np.tile(np.arange(m) / m, n), u], 1)
    return v, fs, uv, u

def grid(nu: int, nv: int, fn: Surface, closed_u: bool = False) -> tuple[F64, Faces, F64]:
    """Parametric surface fn(u,v)->(x,y,z) with u,v arrays in 0..1. Returns vertices, faces, uv."""
    u = np.linspace(0, 1, nu, endpoint=not closed_u)
    v = np.linspace(0, 1, nv)
    us, w = np.meshgrid(u, v)
    vs = np.stack(fn(us, w), -1).reshape(-1, 3).astype(float, copy=False)
    fs: Faces = []
    for j in range(nv - 1):
        for i in range(nu if closed_u else nu - 1):
            a = j * nu + i
            b = j * nu + (i + 1) % nu
            fs.append((a, b, b + nu, a + nu))
    return vs, fs, np.stack([us.ravel(), w.ravel()], 1)

def ellipsoid(c: Row, r: Row, nu: int = 24, nv: int = 14) -> tuple[F64, Faces, F64]:
    return grid(
        nu=nu,
        nv=nv,
        fn=lambda u, v: (
            c[0] + r[0] * np.sin(np.pi * v) * np.cos(2 * np.pi * u),
            c[1] + r[1] * np.sin(np.pi * v) * np.sin(2 * np.pi * u),
            c[2] + r[2] * np.cos(np.pi * v),
        ),
        closed_u=True,
    )
