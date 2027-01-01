"""弯楦玛丽珍。纸样与缝份用毫米；交给蒙皮和网格上下文时统一换成米。"""
from __future__ import annotations


def _materials():
    from common import toon

    def dye(name, day, night, *, lacquer=False, knit=False):
        tones = toon.Tones(half=(.16, .55), deep=(.31, (.73, .72, .88)), contact=.22, hug=.13)
        # 漆面只在圆楦转折处保留窄亮点，鞋口、袜面与鞋底不要共用漆光。
        m = toon.toon(name, day, night, threshold=.075, cast=.73, rim=.47 if knit else .62,
                      spec=.21 if lacquer else 0., spec_col="#BDC7EF", spec_size=.993,
                      tones=tones, rim_depth=.008)
        if lacquer:
            toon.finish(m, toon.Matter(occ=.21, form=.19, soft=.024, pen=.031))
            toon.gloss(m, amount=.104, color="#DEE3FF", rough=.16, aniso=.11)
        if knit:
            toon.finish(m, toon.Matter(thread=.11, pitch=.00046, grain=.018, grain_size=.00064,
                                       fuzz=.068, occ=.18, form=.15, soft=.044, trans=.042))
            if not m.get("silk"):
                toon.silk(m, wide=None, peak="#FFFDFD", broad=.046, narrow=.041, shade=.28,
                          thread=.12, wave=.025, band=.04)
                m["silk"] = 1
        return m

    return dict(
        kid=dye("mj_violet_patent", "#3B3D66", "#272A4D", lacquer=True),
        roll=dye("mj_folded_edge", "#282A4D", "#1F1E3B"),
        suede=dye("mj_lining", "#F2E2DA", "#BBA7A7"),
        seat=dye("mj_glove_suede", "#FFF1E7", "#D3BDBB"),
        welt=dye("mj_inked_welt", "#20203E", "#111328"),
        sole=dye("mj_stacked_sole", "#393952", "#25253F"),
        rubber=dye("mj_heel_lift", "#28283E", "#1B1B32"),
        stitch=dye("mj_waxed_cord", "#AD99A3", "#66576B"),
        sock=dye("sock_pearl_knit", "#FFF9FC", "#DCCFDE", knit=True),
        rib=dye("sock_purl_knit", "#F8F1F7", "#D2C2D7", knit=True),
        gold=toon.gold("mj_champagne", stops=[(0., "#945948"), (.24, "#C17C5E"),
                       (.43, "#F5C59A"), (.49, "#FFF2DB"), (.53, "#D68A63"),
                       (.69, "#EFC297"), (.84, "#FFF6E5"), (1., "#F5CEA5")], rim=.62),
    )


class Cut:
    """One set of registered panels per material group. Keep the UV cut off the welded mesh."""

    def __init__(self, name, swatches, line=0., ink="#17162D"):
        self.name, self.swatches = name, swatches.split()
        self.line, self.ink = line, ink
        self.vertices, self.faces, self.uvs, self.colors, self.widths = [], [], [], [], []
        self.count = 0

    def add(self, x, color=0, *, annular=False, taper=1., reverse=False):
        """Grid of closed contours; turn the two ends into caps or join them into a hollow return."""
        import numpy as np
        from common.top_geo import sheet_faces

        x = np.asarray(x, float)
        rows, cols = x.shape[:2]
        start = self.count
        self.count += rows * cols
        self.vertices.append(x.reshape(-1, 3))
        self.widths.append(np.broadcast_to(taper, (rows, cols)).ravel())
        k = rows if annular else rows - 1
        cells, ij = sheet_faces(k + 1, cols, cu=True, flip=reverse)
        self.faces.extend((cells % (rows * cols)) + start)
        self.colors.append(np.broadcast_to(color, (k, cols)).ravel())
        # The circumference unwraps on the last meridian; the other coordinate is
        # arc length on the pattern, including the small rolled lips and lining.
        span = np.linalg.norm(np.roll(x, -1, 0) - x, axis=-1).mean(axis=1)[:k]
        v = np.r_[0., span.cumsum()]
        v /= v[-1]
        self.uvs.append(np.column_stack((ij[..., 1].ravel()/cols, v[ij[..., 0].ravel()])))
        if annular:
            return
        # Pair the two sides of each contour. No flat n-gon across a pitched insole.
        h = cols // 2
        for row, flip, mat in ((0, not reverse, self.colors[-1][0]),
                                (rows-1, reverse, self.colors[-1][-1])):
            angles = np.arange(cols) * (2.*np.pi/cols)
            disk = .5 + .49 * np.column_stack((np.sin(angles), -np.cos(angles)))
            pieces = [[0, 1, cols-1]]
            pieces.extend([i, i+1, cols-1-i, cols-i] for i in range(1, h-1))
            pieces.append([h-1, h, h+1])
            if flip:
                pieces = [f[::-1] for f in pieces]
            self.faces.extend(tuple(start + row*cols + i for i in f) for f in pieces)
            self.uvs.append(disk[np.concatenate(pieces)])
            self.colors.append(np.full(h, mat))

    def sew(self, ctx, fabrics, last):
        import numpy as np
        from common import footfit

        xyz = np.concatenate(self.vertices) * .001
        fabrics = [fabrics[k] for k in self.swatches]
        width = np.concatenate(self.widths) if self.line else None
        if self.name in ("mj_sole", "mj_heel"):
            width *= np.clip((xyz[:,2]-.00074)/.003, 0., 1.)
        uv = np.concatenate(self.uvs)
        for side, sign in (("L", 1), ("R", -1)):
            v = xyz * (sign, 1., 1.)
            w = footfit.weights(last, side, v, np.arange(len(v)))
            # Both the geometry and each UV corner need their order reflected.
            if sign < 0:
                counts = np.array([len(f) for f in self.faces])
                ends = counts.cumsum()
                reverse = np.repeat(2*ends-counts-1, counts) - np.arange(len(uv))
                corners, faces = uv[reverse], [f[::-1] for f in self.faces]
            else:
                corners, faces = uv, self.faces
            ctx.mesh(name=self.name + "_" + side, v=v, fs=faces, uv=corners, weights=w,
                     mats=fabrics, mat_idx=np.concatenate(self.colors), outline=self.line, line=self.ink,
                     thick_w=width, normals="keep", fine=0)


def build(ctx):
    """先缝唯一袜壳、足床和漆皮，再让宿主按三者的实物内壁生成带趾足网。"""
    from common import design
    from . import hosiery, maryjane
    last = design.section("last_fit")
    fabrics = _materials()
    cuts = (hosiery.stocking(last),maryjane._upper(),*maryjane._soles(),maryjane._heel(),
            maryjane._bridge(),*maryjane._bezel(),maryjane._seams())
    if not set(last["shells"]).issubset({part.name+"_" for part in cuts}):
        raise ValueError("鞋楦的支撑里层未全部落位")
    for part in cuts:
        part.sew(ctx,fabrics,last)
    ctx.after.append(_flat_sole)


def _flat_sole(rig):
    """真实底面是站高基准，倒壳在触地处收墨，踵与掌底保持同高。"""
    import bpy
    for ob in rig.children:
        if not ob.name.startswith(("mj_sole_", "mj_heel_")):
            continue
        ink = next(m for m in ob.modifiers if m.type == "SOLIDIFY" and m.name == "Outline")
        ink.thickness_vertex_group = 0.
        # 色线的视向后退只用于摄影。让量体阶段和最终视口同样读取物理鞋底，
        # 否则被向视点反向压入的底缘会让真鞋悬在站高基准上方。
        for modifier in ob.modifiers:
            if modifier.type == "NODES" and modifier.name == "Push":
                modifier.show_viewport = False
    bpy.context.view_layer.update()
