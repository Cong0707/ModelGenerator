"""Gravity-cut bell skirts and gathered bindings. Distances in metres, front at −Y.

The drafting half is independent of the host. A course is a sheet of material,
not a horizontal world plane: the same phase moves the ridge and lifts the hem.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import pi, tau

import numpy as np

from .cloth_panels import unit
from .flat_pattern import drops, lerp
from .gathers import Gathers
from .pleating import gather_profile
from .runtime import NATIVE


def _ease(t):
    q = np.clip(t, 0., 1.)
    return q*q*(3. - 2.*q)


def _seam(path):
    p = np.asarray(path, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("A seam needs at least three finite spatial stations")
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if np.any(np.diff(d) < 1.e-8):
        raise ValueError("Remove repeated seam stations before gathering")
    return p, d/d[-1], d[-1]


def flounce(path, outward, normal, width=.032, *, folds=None, depth=.34, lift=.23,
            angle=62., rows=12, divisions=12, tuck=.001, inset=0.):
    """Ruffle an open seam, including a rounded U or a headband, in physical arc length.

    Supply a constant or per-station cross-grain and face normal. At the root
    the edge follows the seam; at the rim the cloth turns in depth, not just
    up and down in the image. `inset` laps the seam, `tuck` hides the raw lip.
    """
    p, stations, length = _seam(path)
    if not np.isfinite(width) or width <= 0.:
        raise ValueError("Ruffle width must be finite and positive")
    count = max(2, round(length/(1.24*width))) if folds is None else folds
    if min(width, count, rows, divisions) <= 0 or not 0. < angle < 86.:
        raise ValueError("Invalid ruffle dimensions or fold angle")
    u = np.linspace(0., 1., count*divisions+1)[None, :]
    v = np.linspace(0., 1., rows+1)[:, None]
    drift = min(1., count/10.)
    travel = count*u + drift*(.093*np.sin(tau*3*u) + .075*np.sin(tau*7*u))
    phase = travel % 1.
    run, ridge = gather_profile(np.deg2rad(angle), phase)
    t = u + (run-phase)*v**1.35/count

    def sample(field):
        data = np.broadcast_to(np.asarray(field, float), p.shape)
        return np.stack([np.interp(t, stations, q) for q in data.T], -1)

    out = unit(sample(outward))
    front = sample(normal)
    front = unit(front - np.sum(front*out, axis=-1, keepdims=True)*out)
    if np.min(np.linalg.norm(front, axis=2)) < .98:
        raise ValueError("Facing and cross-grain must span a plane")
    fall = width*v*(.89 + .19*ridge + .052*np.sin(tau*5*u+.3)) - inset
    fullness = min(width*depth, .43*length/count)
    crest = fullness*v**.84*(2*ridge-1.)*(.88+.12*np.cos(tau*3*u))
    face = width*lift*v + crest + .12*width*np.sin(pi*v) - tuck*(1-v)
    return sample(p) + out*fall[..., None] + front*face[..., None]


@dataclass(frozen=True, slots=True)
class Bell:
    """One envelope shared by any number of overlaid panels and petticoats.

    `radii` gives waist half-width, front and rear depth. `lift` raises the
    flanks by a fraction of the drop. Each signed layer has a reserved radial
    lane; increasing the fold depth reserves more room, not less clearance.
    """
    waist: float
    length: float
    radius: float
    radii: tuple[float, float, float] = (.112, .103, .078)
    depth: tuple[float, float] = (.80, .96)
    axis_y: float = 0.
    lift: float = .16
    fullness: float = .26
    relief: float = .024
    gap: float = .006
    back_lift: float = 0.

    @classmethod
    def from_sheet(cls, sheet, *, hem_allowance=.095, waist_offset=0., width_scale=.915, **kwargs):
        """Draft from the metre-valued output of illustration.measure, excluding the frill."""
        size = sheet["dimensions_m"]
        return cls(size["waist_z"]+waist_offset, size["skirt_length"]-hem_allowance,
                   .5*width_scale*size["hem_width"], **kwargs)

    def __post_init__(self):
        if not np.isfinite([self.waist, self.length, self.radius, *self.radii, *self.depth, self.axis_y,
                            self.lift, self.fullness, self.relief, self.gap, self.back_lift]).all():
            raise ValueError("Expected finite dimensions")
        if not -.2 <= self.back_lift <= .25:
            raise ValueError("Back lift is measured as a fraction of the drop")
        if not 0 < self.length < self.waist or not 0 <= self.lift < .45:
            raise ValueError("Check the standing height, drop and side lift")
        if min(self.depth) <= 0 or min(self.radii) <= 0 or self.radius <= max(self.radii):
            raise ValueError("The hem must clear the supporting waist")
        if not 0 < self.gap or not 0 < self.relief < self.radius*.25 or not 0 <= self.fullness <= 1:
            raise ValueError("Invalid layer spacing, relief or fullness")

    def hem(self, a):
        # Share the lifted side seam and low front and back across all layers.
        side = np.sin(a)**2
        return self.waist - self.length*(1 - self.lift*side - .5*self.back_lift*(1.-np.cos(a)) + .022*np.cos(3*a+.28)*side)

    def coordinates(self, a, z):
        return np.maximum(0., (self.waist-z)/(self.waist-self.hem(a)))

    def envelope(self, a, z):
        t = np.minimum(self.coordinates(a, z), 1.14)
        # The bias flares over the hip, then falls with a quieter vertical tangent.
        swing = t + self.fullness*t*(1.-t)*(1.92-.64*t) + .024*np.sin(2*pi*t)*(1.-t)
        x, front, back = self.radii
        rx = lerp(x, self.radius, swing)
        forward = np.cos(a) >= 0
        ry = lerp(np.where(forward, front, back), self.radius*np.where(forward, *self.depth), swing)
        return 1./np.hypot(np.sin(a)/rx, np.cos(a)/ry)

    def surface(self, a, z, lane=0, wave=0.):
        """Front-relative polar surface; wave is bounded to [-1,1] in each lane."""
        t = np.minimum(self.coordinates(a, z), 1.)
        amplitude = self.relief*(.045+.955*t**.88)
        r = self.envelope(a, z) + lane*(self.gap+amplitude) + .5*amplitude*np.clip(wave, -1., 1.)
        return np.stack(np.broadcast_arrays(r*np.sin(a), self.axis_y-r*np.cos(a), z), -1)

    def panel(self, lane=0, *, limits=(0., tau), folds=22, drop=0., rows=54, divisions=12, phase=0.):
        """A ring or an open gore, waist to hem, with an independent grain and seam."""
        lo, hi = limits
        if not 0 < hi-lo <= tau+1.e-6 or folds < 3 or divisions < 5 or rows < 4:
            raise ValueError("Invalid angular cut or cloth sampling")
        open_cut = hi-lo < tau-1.e-6
        u = np.linspace(0., 1., folds+1)
        edges = lo+(hi-lo)*(u+.12*np.sin(2*tau*u)/folds+.059*np.sin(3*tau*u)/folds)
        peaks = 42.+11.*np.cos(3*tau*u[:-1]+phase)+4.*np.sin(5*tau*u[:-1])
        pat = Gathers(edges, divisions, peaks, root=12., power=.79, endpoint=open_cut)
        breath = pat.smooth(.84+.16*np.sin(3*tau*u[:-1]+phase))

        def section(t, a, ridge):
            crease = (ridge*2.-1.)*breath
            ripple = self.relief*(.44*crease + .32*np.sin(5*a+phase) + .13*np.sin(9*a))
            bottom = self.hem(a)-drop+ripple
            return lerp(self.waist, bottom, t), crease

        def curve(a, z, ripple):
            # A small travelling bias, anchored at both cut edges and the waistband.
            t = self.coordinates(a, z)
            hold = np.sin(pi*(a-lo)/(hi-lo)) if open_cut else 1.
            drift = .072*hold*np.sin(2*a+.75+phase)*np.sin(pi*t)
            return self.surface(a+drift, z, lane, ripple)

        return pat.loft(np.linspace(0., 1., rows+1), section, curve).points[:, ::-1]

    def petticoat(self, tier=0, *, fall=.065, folds=38, divisions=12, rows=20):
        """Hang a full, ruffled tier inside the bell. Successive tiers sit deeper and lower."""
        if tier < 0 or fall <= 0 or folds < 4:
            raise ValueError("Use a non-negative tier and a positive fall")
        u = np.linspace(0., tau, folds+1)
        pat = Gathers(u, divisions, 66.+6*np.cos(3*u[:-1]), root=10., power=.72)
        lead = self.relief+.044
        depth = min(.32*fall, self.radius*1.64/folds)
        def section(t, a, ridge):
            wobble = (2*ridge-1)*(.92+.08*np.sin(7*a))
            z = self.hem(a) + lead*(1.-t) - t*fall*(1.+.60*tier)
            z += t**2*(.012*wobble + .006*np.sin(5*a+.8))
            return z, wobble
        def flare(a, z, ripple):
            below = self.hem(a)-z
            # Stay inside through the turned hem. Open only after it has passed.
            open_ = _ease((below-.93*self.relief)/(.68*fall))
            ease = _ease((below+lead)/(lead+fall))
            inset = .5*self.relief + self.gap + depth + tier*(2*depth+2*self.gap)
            radius = self.envelope(a, z) - inset + depth*ripple*ease + open_*(depth+.023)
            return np.stack((radius*np.sin(a), self.axis_y-radius*np.cos(a), z), -1)
        return pat.loft(np.linspace(0., 1., rows+1), section, flare).points[:, ::-1]

    def bib(self, drop, width, *, top_width=None, roundness=.28, lane=2, rows=50, cols=80):
        """A hanging front panel with a continuous rounded lower edge and a stable print chart.

        x and z are laid out first. Do not squeeze an entire last UV row to a pin.
        The hem is sampled by its actual perimeter, including both tangent joins.
        """
        if not 0 < drop < self.length or not 0 < roundness < .5 or width <= 0:
            raise ValueError("Invalid front length, width or corner radius")
        t = np.linspace(0., 1., rows+1)[:, None]
        u = np.linspace(1., -1., cols+1)[None, :]
        half = lerp((top_width or self.radii[0]*1.55)*.5, width*.5, np.sin(t*pi/2)**1.35)
        # A circular boundary in the last course; ease into the two vertical sides.
        rise = drop*roundness*(1.-np.sqrt(np.maximum(0., 1.-u*u)))
        z = self.waist-drop*t+rise*t**2
        x = half*u
        a = np.arcsin(np.clip(x/self.envelope(0., z), -.94, .94))
        for _ in range(6):
            r = np.linalg.norm(self.surface(a, z, lane)[..., :2] - (0., self.axis_y), axis=-1)
            a = np.arcsin(np.clip(x/r, -.94, .94))
        p = self.surface(a, z, lane)
        # Bias folds are pulled high at the corners; hold their side seams on the envelope.
        pull = t+.33*u*u*(1.-.45*t)
        fan = .004*np.cos(5*pi*u+.55*t)+.007*np.sin(8*pi*pull)
        p[..., 1] -= (fan+.004)*np.sin(pi*t)**1.3*(1.-u*u)
        return p


def bib_trim(p, width=.033, **kwargs):
    """Walk left seam → hem → right seam only once. No third strip or collapsed centre."""
    path = np.vstack((p[:-1, -1], p[-1, ::-1], p[-2::-1, 0]))
    tangent = unit(np.gradient(path, axis=0))
    side = unit(np.cross(tangent, (0., -1., 0.)))
    front = unit(np.cross(side, tangent))
    return flounce(path, side, front, width, inset=.002, tuck=.0012, **kwargs)


if NATIVE:
    from . import cloth_pattern, top_cloth

    def sew(ctx, name, points, mats, bind="hips", *, ring=False, thickness=.00135,
            ink=.001, line="line", trim=None, label=0, reverse=False):
        """Line, bind and roll a cut. `trim` is an optional (slot, distance, width) cord."""
        p = points[:, ::-1] if reverse else points
        cut = cloth_pattern.Panel(p, ring, equal_turn=True, epsilon=1.e-9)
        cut.uv[..., 1] = np.linspace(0., 1., len(p))[:, None]
        height = cut.hem((.003, .00032), (top_cloth.Couched(.0021, .00135, .00024),))
        if trim is not None:
            slot, centre, breadth = trim
            dist = drops(p.transpose(1, 0, 2)).T
            label = np.where(abs(cut.cells(dist)-centre) <= breadth*.5, slot, label)
        shell, ids = cut.sew(thickness, height, label, min(1, len(mats)-1), 0)
        return ctx.mesh(name, shell.v, shell.f, mats, bind, uv=shell.u, mat_idx=ids,
                        outline=ink, line=line, fine=1, crease=0., normals="keep")
