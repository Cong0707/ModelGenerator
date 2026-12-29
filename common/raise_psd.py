"""Raised-arm pose-space corrections, in rest space before the armature modifier.

Each fitted part may keep its own map to the original net. Otherwise the same
sample table is used directly or transferred to a changed topology.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
import os
from typing import Final, Literal, Protocol

import numpy as np

from common.design import section
from common.kinds import F32, F64, Ints
from common.paths import PROJECT
from common.runtime import NATIVE
from common.say import say
from common.transfer import Carry

if NATIVE:
    import bpy

    from common.bl import driver, fill, find, mesh, read

type Way = Literal["LOC_X", "LOC_Y", "LOC_Z", "ROT_Y"]

_ENABLED: Final[bool] = section("raise_psd").get("enabled", False)
_FOLDER = PROJECT / "common" / "data" / "pose"
HERE: Final[str] = _FOLDER.as_posix()
FILE: Final[str] = (_FOLDER / "raise_psd.npz").as_posix()
REST: Final[str] = (_FOLDER / "raise_psd_rest.npz").as_posix()
# Expressions and channel names are tied to the order of the fitted coefficient blocks.
TERMS: Final = ("", "*8*f", "*64*f*f", "*25*(j-.035)", "*cos(t)", "*sin(t)", "*8*x")
VARS: Final = ("h", "hf", "hf", "hj", "ht", "ht", "hx")
TURN: Final = "smoothstep(1.2,1.95,abs(t))*(1-smoothstep(.17,.26,h))"
WAYS: Final[tuple[tuple[str, Way, str], ...]] = (
    ("h", "LOC_Y", "x_el."), ("f", "LOC_Z", "x_el."), ("x", "LOC_X", "x_el."),
    ("j", "LOC_Y", "x_sh."), ("t", "ROT_Y", "upperarm."),
)


def expression(nodes: F64, k: int, d: int) -> str:
    """driver expression of hat k times term d"""
    n = [f"{x:.3f}" for x in nodes]
    e = f"smoothstep({n[k]},{n[k + 1]},h)" + (f"*(1-smoothstep({n[k + 1]},{n[k + 2]},h))" if k + 2 < len(n) else "")
    return e + TERMS[d]


class Carrier(Protocol):
    """What carries a shape from the net a part once had (old, metres) to the net it has now."""

    @property
    def old(self) -> F64: ...
    def __call__(self, shape: F64, /) -> F64: ...


# a part that knows its own old net, and the metres that every raised arm adds to it (cloth that is drawn over the arm
# loses the folds of the rest pose)
type Own = tuple[Carrier, F64]

MAP: Final[dict[str, Own]] = {}


def _moved(rest: F32, i: Ints, d: Ints, by: Carry | Own | None, raised: bool) -> F32:
    """Where the vertices lie when those of the old net numbered i have gone by d (hundredths of a millimetre)."""
    x = rest.copy()
    if by is None:
        x[i] += d.astype(np.float32) * 1e-5
    elif isinstance(by, Carry):
        x += by(i, d) * 1e-5
    else:
        carry, lift = by
        full = np.zeros((len(carry.old), 3))
        full[i] = d * 1e-5
        x += carry(full) + (lift if raised else 0)
    return x


def rest_mesh(part: str) -> F64:
    """Original net, converted from hundredths of a millimetre to metres."""
    with np.load(REST, allow_pickle=False) as nets:
        return nets[part] * 1e-5


def _shapes(
    archive: Mapping[str, np.ndarray],
    q: str,
    nodes: F64,
    rest: F32,
    by: Carry | Own | None,
) -> Iterator[tuple[str, F32, str, str]]:
    """Stream one part and side in archive order: name, absolute positions, driver, inputs."""
    _, side = q.split(":")
    i: Ints = archive[q + "|i"]
    ds: Ints = archive[q + "|d"]
    m = len(nodes) - 1
    if m < 1 or len(ds) % m or len(ds) > m * min(len(TERMS), len(VARS)):
        raise ValueError(f"Invalid number of correction blocks: {q}")
    for j, delta in enumerate(ds):
        d, k = divmod(j, m)
        x = _moved(rest, i, delta, by, raised=d == 0)
        yield f"UP.{side}.{k}{d}", x, expression(nodes, k, d), VARS[d]
    if q + "|ti" in archive:
        x = _moved(rest, archive[q + "|ti"], archive[q + "|td"], by, raised=False)
        yield f"TURN.{side}", x, TURN, "ht"


if NATIVE:
    def _key(rig: bpy.types.Object, o: bpy.types.Object, name: str, x: F32, expr: str, use: str) -> None:
        """One shape of a part: its vertices go to x as far as expr says."""
        b = o.shape_key_add(name=name, from_mix=False)
        fill(b.data, "co", x.ravel())
        b.slider_min, b.slider_max = -10, 10
        b.value = 0.0
        dr = driver(b, "value")
        for letter, way, bone in WAYS:
            if letter not in use:
                continue
            v = dr.variables.new()
            v.name = letter
            v.type = "TRANSFORMS"
            g = v.targets[0]
            g.id = rig
            g.bone_target = bone + name.split(".")[1]
            g.transform_type = way
            g.transform_space = "LOCAL_SPACE"
            if letter == "t":
                g.rotation_mode = "SWING_TWIST_Y"
        dr.expression = expr


def apply(rig: bpy.types.Object) -> None:
    """Install calibrated shapes once the accessory bones and their constraints exist."""
    if not _ENABLED:
        return
    if not NATIVE:
        raise RuntimeError("Applying pose-space keys requires the authoring host")
    if not os.path.exists(FILE):
        say("raise_psd: no", FILE, "- raised arms keep the plain skin")
        return
    n = 0
    with np.load(FILE, allow_pickle=False) as zs:
        nodes: F64 = zs["nodes"]
        for q in map(str, zs["parts"]):
            part, _ = q.split(":")
            if (o := find(bpy.data.objects, part)) is None:
                say("raise_psd: no part", part)
                continue
            me = mesh(o)
            vs = np.empty(len(me.vertices) * 3, np.float32)
            read(me.vertices, "co", vs)
            rest = vs.reshape(-1, 3)
            i: Ints = zs[q + "|i"]
            by: Carry | Own | None = MAP.get(part)
            if by is not None:
                say("raise_psd:", part, "carries its shapes over by itself")
            elif i.max() >= len(rest) or np.abs(rest[i] - zs[q + "|v"]).max() > 2e-3:
                by = Carry(rest_mesh(part), rest)
                say("raise_psd:", part, f"has a new net, shapes carried over ({by.far * 1000:.1f} mm apart at most)")
            if me.shape_keys is None:
                _ = o.shape_key_add(name="Basis", from_mix=False)
            for name, x, expr, use in _shapes(zs, q, nodes, rest, by):
                _key(rig, o, name, x, expr, use)
                n += 1
    say("raise_psd:", n, "shapes")
