"""Explicit guide, section and dye operations for bound hair. No implicit cut.
Supply centre lines in millimetres, with a half-width at every station.
Each caller owns the parting, number of lanes, tip shapes, swing and palette.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import groom, hair_dye, hairfan, hairlock, hairlook, hairsheet


@dataclass(frozen=True, slots=True)
class HeadFrame:
    """Keep the embedded roots in skull space; compensate pose scaling below them."""

    scale: float = 1.
    pivot_z: float = 0.
    transition: tuple[float, float] = (1550., 1350.)

    @classmethod
    def measured(cls, ctx, *, transition=(1550., 1350.)):
        """Use the same measured cranium and pivot as the production head hook."""
        from .placement import head_draft
        bone = next(b for b in ctx.bones if b.name == "head")
        skull = next(o.data for o in ctx.objs if o.name == "head")
        scale, pivot = head_draft(skull, bone.head, bone.tail)
        return cls(scale, 1000.*pivot.z, transition)

    def draft(self, rows):
        if self.scale <= 0 or self.transition[0] <= self.transition[1]:
            raise ValueError("Expected positive head scale and descending release heights")
        stations = np.asarray(rows, float)
        gain = hairlock.ss(*self.transition, stations[:, 2]) * (1. - 1. / self.scale)
        return stations - (stations - (0., 0., self.pivot_z, 0.)) * gain[:, None]


@dataclass(frozen=True, slots=True)
class Silk:
    """A two-stop colour wash over the existing strand maps and anisotropic lobe."""

    base: tuple[str, str] = (hairlook.MAT_BASE, hairlook.TIPS[0])
    shade: tuple[str, str] = (hairlook.MAT_SHADE, hairlook.TIPS[2])
    shine: tuple[str, str] = (hairlook.MAT_SPEC, hairlook.TIPS[0])
    ramp: tuple[float, float] = (.48, .89)
    strength: float = .78
    glint: float = .36

    def __post_init__(self):
        if not 0. <= self.ramp[0] < self.ramp[1] <= 1. or not 0. <= self.strength <= 1. or not 0. <= self.glint <= 1.:
            raise ValueError("Expected an increasing dye range and strengths within [0,1]")

    def paint(self, layer):
        length, seed, _ = layer.field("ha")
        start, end = self.ramp
        wash = layer.net.step(length, start + .14 * (end - start) * seed, end)
        cover = layer.net.step(length, .22, .55) * (.44 + .56 * wash)
        # Two soft envelopes modulate the existing anisotropic reflection, not the albedo.
        step = layer.net.step
        s = length - .055*seed
        band = step(s, .32, .42)*step(s, .54, .44) + .58*step(s, .58, .645)*step(s, .75, .665)
        layer.wash(band, wash, (("SpecColor", *self.shine, None, self.glint),))
        layer.wash(cover, wash, (
            ("Base", *self.base, None, self.strength),
            ("Shade", *self.shade, None, self.strength * .94),
            ("TipLit", *self.base, None, self.strength * .56),
            ("TipShade", *self.shade, None, self.strength * .57),
        ))


def _back(points):
    normals = np.zeros_like(points)
    normals[:, 0] = .38 * np.tanh(points[:, 0] / (1.5 * hairlock.HA))
    normals[:, 1] = 1.
    return hairlock.unit(normals)


def _front(points):
    return np.broadcast_to(np.array([0., -1., 0.]), points.shape)


class WaveGroom:
    def __init__(self, ctx, *, prefix="wave", frame=None, silk=Silk(), suspension=None):
        self.b = hairlock.Build(ctx)
        self.prefix, self.frame, self.silk = prefix, frame or HeadFrame.measured(ctx), silk
        _, self.y, self.z = hairlock.C0 * 1000
        self.radius = hairlock.HA * 1000
        self.depth = hairlock.HBB * 1000
        release = hairlock.FREE_Z[0]
        self.policy = suspension or groom.Suspension(
            "hair", hairlock.Swing(.48, .23, .28, .31, .008),
            (release - .024, release + .035), release + .028, "descent", .055)
        self.front = groom.GuideSet(self.b, hairlock.Style(facing=_front, under=.16, melt=(0., .005)),
                                    "both", .48, 58, 1000., True, suspension=self._hang)
        self.back = groom.GuideSet(self.b, hairlock.Style(facing=_back, k=5., under=.19, melt=(0., .016)),
                                   "wide", .51, 84, 1000., True, suspension=self._hang)

    def _hang(self, name):
        return self.policy

    def rear(self, bag, side, rows, **style):
        return self.back.lock(bag, side, self.frame.draft(rows), **style)

    @staticmethod
    def guide(rail):
        """Validate a root-to-tip path and return its normalised arc coordinate."""
        p = np.asarray(rail, float)
        if (p.ndim != 2 or p.shape[1] != 4 or len(p) < 3 or not np.isfinite(p).all()
                or np.any(p[:, 3] < 0.) or not p[:, 3].any() or p[-1, 3] != 0.):
            raise ValueError("Provide XYZ and nonnegative half-widths, ending in a tip")
        d = hairlock.way(p[:, :3])
        if np.any(np.diff(d) <= 1.e-7):
            raise ValueError("Remove coincident guide stations")
        return p.copy(), d/d[-1]

    def curtain(self, bag, rail, *, lanes, section, nodes, backing, backing_bag,
                backing_style=None, **style):
        """Loft caller-defined cross-sections along a rail and close the gaps with one bed.

        lanes contains distinct signed transverse positions. section(path, arc, lane)
        returns a full XYZW rail. backing is a separate continuous guide; it follows
        the nearest central link. No assumption about length, parting or curl direction.
        """
        line, arc = self.guide(rail)
        q = np.asarray(lanes, float)
        if (q.ndim != 1 or not len(q) or not np.isfinite(q).all() or np.any(np.diff(q) <= 0.)
                or nodes < 2 or not bag or not backing_bag or bag == backing_bag):
            raise ValueError("Supply increasing lane centres, separate bags and at least two links")
        cards = [self.guide(section(line.copy(), arc, x))[0] for x in q]
        bed, _ = self.guide(backing)
        chains = [f"{self.prefix}_{bag}_{i}" for i in range(len(q))]
        for chain, card in zip(chains, cards):
            self.rear(bag, 1, card, drape=chain, nodes=nodes, **style)
        self.rear(backing_bag, 1, bed, drape=chains[int(np.argmin(abs(q)))], **(backing_style or {}))
        return chains

    def cascade(self, rail, *, side, layers):
        """Distribute user-supplied XYZW offset fields in arc length. No hidden guide.

        Each layer is (bag, chain, link_count, deformation, style). deformation is
        None or a function of the path and arc returning a new guide. Set link_count
        to zero to follow an existing chain. A single straight rail is valid.
        """
        line, arc = self.guide(rail)
        if side not in (-1, 1) or not layers:
            raise ValueError("Supply a side and at least one layer")
        for bag, chain, count, deformation, style in layers:
            card = line.copy() if deformation is None else deformation(line.copy(), arc)
            self.rear(bag, side, self.guide(card)[0], drape=chain, nodes=count, **style)
        return self

    def fan(self, bag, rows, *, side, chain, shares, branches, split, ridges=(), **style):
        """Fork a connected relief sheet; all tip directions and the split are explicit."""
        if side not in (-1, 1) or len(branches) != len(shares) or not 0. < split < 1.:
            raise ValueError("One branch per share and an interior fork are required")
        guide = self.frame.draft(self.guide(rows)[0]) * .001
        guide[:, 0] *= side
        path = guide[:, :3]
        arc = hairlock.way(path)
        width = list(zip(arc/arc[-1], guide[:, 3]))
        fork = hairfan.Fan.weighted(shares).fork(branches, side, t=split)
        style.setdefault("facing", _back)
        hairsheet.sheet(self.b, bag, chain, path, width, fork, list(ridges), self.policy.rigid, **style)

    def finish(self, *, variants=None, outlines=None):
        """Flush only explicitly authored bags. No fringe, temple or other hidden additions."""
        if not any(bag.size for bag in self.b.bags.values()):
            raise ValueError("Add an explicit guide before material assignment")
        self.b.renorm()
        silk = hairlook.material("HAIR_Silk", threshold=.13, cast=.72, rim=.66, anisotropic=True)
        copies = {}
        for name, bag in self.b.bags.items():
            outline = (outlines or {}).get(name, .00078)
            bag.flush(self.b.ctx, f"{self.prefix}_hair_{name}", silk, outline)
            dye = (variants or {}).get(name, self.silk)
            if dye is not None:
                hair_dye.coat(self.b.ctx.objs[-1], copies, silk.name, dye.paint, mode=dye)
