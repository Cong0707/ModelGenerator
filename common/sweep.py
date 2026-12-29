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


def ring_grid(center: F64, first: F64, second: F64, angles: F64, radius: float | F64) -> F64:
    """Circular stations in explicit frames. Radius is scalar or an (along, around) field.

    The caller supplies the seam and orientation via the cosine and sine axes. This
    also supports a single pair of fixed axes for a straight length of wire.
    """
    a = np.asarray(angles, float).reshape(1, -1, 1)
    u = np.broadcast_to(first, center.shape)[:, None]
    v = np.broadcast_to(second, center.shape)[:, None]
    radial = np.cos(a) * u + np.sin(a) * v
    return center[:, None] + radial * np.asarray(radius, float)[..., None]


def ring_skin(v: F64, q: int, *, root_disk: tuple[float, float, float] | None = None) -> tuple[Faces, F64]:
    """Close a stack of q-sided rings. The seam wraps positions, never UVs.

    By default both ends are flat polygons. With root_disk=(u, v, radius), the
    caller appends two poles (tip, root); the root has an isolated UV disk and
    the tip ends at V=1, with a separate midpoint U for each triangle.
    """
    n = len(v)
    if n < 2 or q < 3:
        raise ValueError("a closed sweep needs two rings of at least three sides")
    ids = np.arange(n * q).reshape(n, q)
    nxt = np.roll(ids, -1, axis=1)
    sides = np.stack((ids[:-1], nxt[:-1], nxt[1:], ids[1:]), axis=-1)
    faces: Faces = [tuple(row) for row in sides.reshape(-1, 4).tolist()]
    uv = np.stack(np.meshgrid(np.arange(q + 1) / q, v), axis=-1)
    loops = np.stack((uv[:-1, :-1], uv[:-1, 1:], uv[1:, 1:], uv[1:, :-1]), axis=2).reshape(-1, 2)
    if root_disk is None:
        faces.extend((tuple(reversed(range(q))), tuple(range((n - 1) * q, n * q))))
        return faces, np.vstack((loops, np.full((2 * q, 2), .5)))
    faces.extend((int(i), int(j), n * q) for i, j in zip(ids[-1], nxt[-1], strict=True))
    faces.extend((int(j), int(i), n * q + 1) for i, j in zip(ids[0], nxt[0], strict=True))
    apex = np.stack(((np.arange(q) + .5) / q, np.ones(q)), axis=1)
    tip = np.stack((uv[-1, :-1], uv[-1, 1:], apex), axis=1)
    a = np.arange(q) * (2 * np.pi / q)
    origin = np.broadcast_to(root_disk[:2], (q, 2))
    rim = origin + root_disk[2] * np.stack((np.cos(a), np.sin(a)), axis=1)
    cap = np.stack((np.roll(rim, -1, axis=0), rim, origin), axis=1)
    return faces, np.vstack((loops, tip.reshape(-1, 2), cap.reshape(-1, 2)))
