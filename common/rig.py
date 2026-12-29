"""Rest skeleton, dynamic links, smooth skinning and the shared render/viewport finish.

Bind a design before importing this module.  Bone fitting and chain weights are also
available off-host; only the native branch creates objects, modifiers and node trees.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
import json
import math
from typing import Final, NamedTuple, final

import numpy as np

from common.catmull import smooth_path as smooth_path
from common.design import value
from common.kinds import F32, F64, Floats, Ints, Point, Row, xyz
from common.runtime import NATIVE
from common.sweep import Faces, Surface, ellipsoid, frames, grid, sweep

if NATIVE:
    import bpy

    from common.bl import (
        Domain,
        Kind,
        Layer,
        exact,
        fill,
        find,
        geometry_group,
        layer,
        layer_of,
        mesh,
        nodes_modifier,
        plug,
        pose,
        put,
        read,
        refresh,
        scene,
        setup,
    )

type Weights = list[tuple[str, Ints, F64]]  # bone, numbers of the vertices, how much each follows it
type RestBone = tuple[str, str | None, Point, Point]

# Design-space anchors and per-part finish policies. Never look up a character by name.
BASE: Final[Sequence[RestBone]] = value("rig", "BASE")
S: Final[float] = value("rig", "S", 1.0)
_ORIGINS: Final[dict[str, tuple[float, float]]] = value("rig", "ORIGINS", {})
SUB: Final[int] = 4
_SUBDIVIDED: Final[tuple[str, ...]] = value("rig", "SUBDIVIDED", ())
DENSE: Final[tuple[str, ...]] = value("rig", "DENSE", ())
PUSH: Final[tuple[tuple[str, float], ...]] = value("rig", "PUSH", ())
CREASE: Final[float] = value("rig", "CREASE", 0.0)
SOFT: Final[tuple[str, ...]] = value("rig", "SOFT", ())
_SHELL_NAMES: Final[tuple[str, ...]] = value("rig", "SHELL_NAMES", ())
_SHELL_SUFFIXES: Final[tuple[str, ...]] = value("rig", "SHELL_SUFFIXES", ())


def _project(view: str, px: float, py: float) -> tuple[float, float]:
    if view not in _ORIGINS or not S > 0:
        raise ValueError(f"制图投影需要明确填写比例和视图基点：{view}")
    x, y = _ORIGINS[view]
    return ((x - px if view == "back" else px - x) / S, (y - py) / S)


def front(px: float, py: float) -> tuple[float, float]:
    return _project("front", px, py)


def side(px: float, py: float) -> tuple[float, float]:
    return _project("side", px, py)


def back(px: float, py: float) -> tuple[float, float]:
    return _project("back", px, py)


def push_of(name: str) -> float:
    """First matching prefix gives the depth of the ink hull in metres."""
    return next((v for n, v in PUSH if name.startswith(n)), 0.0)


def subdivided(name: str) -> bool:
    return name.startswith(_SUBDIVIDED)


def smooth_nodes(p: F64, sub: int = SUB) -> F64:
    """points on the C1 curve (Hermite, tangents from both neighbours) through the nodes p (...,K+1,3): K*sub+1
    points, node k is point k*sub"""
    ps = np.asarray(p, float)
    if ps.ndim < 2 or ps.shape[-1] != 3 or ps.shape[-2] < 2 or sub < 1:
        raise ValueError("A curve needs at least two 3D nodes and a positive subdivision count")
    k = ps.shape[-2] - 1
    es = ps[..., 1:, :] - ps[..., :-1, :]
    if k == 1:
        # No interior tangent exists; interpolate a single link exactly.
        q = ps[..., :1, :] + es * (np.arange(sub) / sub)[:, None]
        return np.concatenate((q, ps[..., -1:, :]), axis=-2)
    h = np.linalg.norm(es, axis=-1, keepdims=True) + 1e-9
    d = es / h
    m = np.empty_like(ps)
    m[..., 1:-1, :] = (d[..., :-1, :] * h[..., 1:, :] + d[..., 1:, :] * h[..., :-1, :]) / (
        h[..., 1:, :] + h[..., :-1, :]
    )
    m[..., 0, :] = 1.5 * d[..., 0, :] - 0.5 * m[..., 1, :]
    m[..., -1, :] = 1.5 * d[..., -1, :] - 0.5 * m[..., -2, :]
    t = (np.arange(sub) / sub)[:, None]
    a = 2 * t**3 - 3 * t * t + 1
    b = t**3 - 2 * t * t + t
    c = 3 * t * t - 2 * t**3
    e = t**3 - t * t
    q = (
        a * ps[..., :-1, None, :]
        + b * h[..., None, :] * m[..., :-1, None, :]
        + c * ps[..., 1:, None, :]
        + e * h[..., None, :] * m[..., 1:, None, :]
    )
    return np.concatenate([q.reshape((*ps.shape[:-2], k * sub, 3)), ps[..., -1:, :]], -2)


def _mir(n: str) -> str:
    return n[:-2] + ".R" if n.endswith(".L") else n


@final
@dataclass(frozen=True, slots=True)
class Chain:
    """A hair lock, a rib of the skirt, a ribbon: rest nodes from the root to the tip, and what it is made of (see
    Ctx.chain)."""

    name: str
    parent: str
    pts: F64
    stiff: float
    damp: float
    grav: float
    wind: float
    radius: float
    group: str | None
    collide: bool
    curl: float


@final
class Bone(NamedTuple):
    name: str
    parent: str | None
    head: Point
    tail: Point
    roll: float


@final
class Skin(NamedTuple):
    """A mesh that waits for the rig: what its vertices follow, and its ink line (width, colour, share per vertex)."""

    o: bpy.types.Object
    weights: Weights
    outline: float
    line: str
    thick_w: F64 | None


def attach(rig: bpy.types.Object, ls: Iterable[Chain]) -> None:
    """Store everything the solver needs on the armature (JSON custom property 'dyn', read by dyn.chains)."""
    rig["dyn"] = json.dumps(
        [
            {
                "name": c.name,
                "parent": c.parent,
                "stiff": c.stiff,
                "damp": c.damp,
                "grav": c.grav,
                "wind": c.wind,
                "radius": c.radius,
                "group": c.group,
                "collide": c.collide,
                "curl": c.curl,
                "pts": np.round(np.asarray(c.pts, float), 6).tolist(),
            }
            for c in ls
        ]
    )


@final
class Ctx:
    """Accumulate mutable rest landmarks, then bind all parts before running pose hooks."""

    def __init__(self, base: Sequence[RestBone] | None = None) -> None:
        if base is None:
            base = BASE
        self.bones: list[Bone] = []
        self.chains: dict[str, Chain] = {}
        # what a costume module wants done when the rig stands
        self.after: list[Callable[[bpy.types.Object], None]] = []
        self.objs: list[bpy.types.Object] = []
        self.mesh_w: list[Skin] = []
        # Keep original order: all supplied bones first, then the mirrored side.
        for b in base:
            _ = self.bone(*b)
        for n, p, h, t in base:
            if n.endswith(".L"):
                _ = self.bone(_mir(n), _mir(p) if p else p, (-h[0], h[1], h[2]), (-t[0], t[1], t[2]))

    def bone(self, name: str, parent: str | None, head: Row, tail: Row, roll: float = 0.0) -> str:
        """Ordinary (keyframed) bone, e.g. fingers."""
        h, t = ((float(p[0]), float(p[1]), float(p[2])) for p in (head, tail))
        self.bones.append(Bone(name, parent, h, t, roll))
        return name

    def chain(
        self,
        name: str,
        parent: str,
        pts: Floats | Sequence[Row],
        stiff: float = 0.12,
        damp: float = 0.06,
        grav: float = 1.0,
        wind: float = 1.0,
        radius: float = 0.012,
        group: str | None = None,
        collide: bool = True,
        curl: float = 0.0,
    ) -> str:
        """Dynamic chain (hair lock, skirt rib, ribbon...). pts: rest nodes from root to tip; node 0 is pinned to
        `parent`.
        stiff 0..1 pull back to rest shape per step (root stronger), damp velocity loss, grav/wind multipliers, radius
        for collisions,
        group: chains sharing a group and an order index 'name#k' are laterally linked (skirt, cape). Bones are named
        '<name>.00', '.01', ..."""
        ps = np.array(pts, float)
        if ps.ndim != 2 or ps.shape[1] != 3 or len(ps) < 2 or not np.isfinite(ps).all():
            raise ValueError(f"{name}: a chain needs at least two finite 3D points")
        if name in self.chains:
            raise ValueError(f"Duplicate chain: {name}")
        self.chains[name] = Chain(
            name=name,
            parent=parent,
            pts=ps,
            stiff=stiff,
            damp=damp,
            grav=grav,
            wind=wind,
            radius=radius,
            group=group,
            collide=collide,
            curl=curl,
        )
        return name

    def chain_w(self, name: str, u: Row) -> Weights:
        """Skin weights for vertices at parameter u in 0..1 along the chain -> list of (bone, idx, w)."""
        ks = len(self.chains[name].pts) - 1
        at = np.clip(np.asarray(u, float), 0, 1)
        idx = np.arange(len(at))
        if ks < 3:  # short chains: blend of two links
            x = at * ks - 0.5
            i = np.clip(np.floor(x).astype(int), 0, ks - 1)
            j = np.clip(i + 1, 0, ks - 1)
            f = np.clip(x - i, 0, 1)
            f = f * f * (3 - 2 * f)
            ws = np.zeros((ks, len(at)))
            np.add.at(ws, (i, idx), 1 - f)
            np.add.at(ws, (j, idx), f)
        else:  # cubic B-spline over four links: cloth and ribbons bend as one smooth curve, no kink at the joints
            x = at * ks - 0.5
            i = np.floor(x).astype(int)
            f = x - i
            bs = ((1 - f) ** 3 / 6, (3 * f**3 - 6 * f * f + 4) / 6, (-3 * f**3 + 3 * f * f + 3 * f + 1) / 6, f**3 / 6)
            ws = np.zeros((ks, len(at)))
            for k, bw in zip((-1, 0, 1, 2), bs, strict=True):
                np.add.at(ws, (np.clip(i + k, 0, ks - 1), idx), bw)
            r = np.clip(1 - at * ks, 0, 1)
            ws *= 1 - r * r
            ws[0] += r * r  # the first link stays fully with its root
        return [(f"{name}.{k:02d}", idx[ws[k] > 1e-4], ws[k][ws[k] > 1e-4]) for k in range(ks) if (ws[k] > 1e-4).any()]

    def chain_bones(self) -> Iterator[Bone]:
        """Read fitted points at bind time. The solver moves these links in armature space."""
        for chain in self.chains.values():
            ps = chain.pts
            for k in range(len(ps) - 1):
                yield Bone(f"{chain.name}.{k:02d}", None, xyz(ps[k]), xyz(ps[k + 1]), 0.0)
            if subdivided(chain.name) and len(ps) > 3:
                qs = smooth_nodes(ps)
                for j in range(len(qs) - 1):
                    name = f"{chain.name}.{j // SUB:02d}~{j % SUB}"
                    yield Bone(name, None, xyz(qs[j]), xyz(qs[j + 1]), 0.0)

    if NATIVE:
        def mesh(
            self,
            name: str,
            v: Floats,
            fs: Sequence[Sequence[int]] | Ints,
            mats: bpy.types.Material | Sequence[bpy.types.Material],
            weights: str | Weights,
            uv: Floats | None = None,
            outline: float = 0.0036,
            smooth: bool = True,
            mat_idx: Row | Ints | None = None,
            line: str = "line",
            uvname: str = "UV",
            thick_w: F64 | None = None,
            layer: str = "char",
            sharp: float | None = None,
            normals: str = "auto",
            fine: int = 1,
            crease: float | None = None,
        ) -> bpy.types.Object:
            """v (n,3) rest positions; fs list of index tuples; mats material or list; weights: bone name (rigid) or list
            of (bone, idx, w);
            normals: 'auto' = recalculated to point outwards, 'flip' = the opposite, 'keep' = your winding. Must point
            OUTWARDS, else shading and ink lines break;
            fine: subdivision levels at render time (0 = keep the polygons), crease: degrees above which an edge stays
            hard (None = CREASE, except for what is SOFT);
            uv (n,2) per vertex or (loops,2); outline width in metres (0 = none); thick_w (n,) 0..1 scales the line
            width."""
            me = bpy.data.meshes.new(name)
            vs = np.asarray(v, float)
            me.from_pydata(vs.tolist(), [], [tuple(map(int, f)) for f in fs])
            me.update()
            if normals != "keep":
                import bmesh

                bm = bmesh.new()
                bm.from_mesh(me)
                _ = bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                if normals == "flip":
                    _ = bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
                bm.to_mesh(me)
                bm.free()
                me.update()
            o = bpy.data.objects.new(name, me)
            scene().collection.objects.link(o)
            for m in [mats] if isinstance(mats, bpy.types.Material) else mats:
                _ = me.materials.append(m)
            if mat_idx is not None:
                fill(me.polygons, "material_index", np.asarray(mat_idx, np.int32))
            fill(me.polygons, "use_smooth", np.full(len(me.polygons), bool(smooth)))
            if uv is not None:
                at = np.asarray(uv, float)
                li = np.empty(len(me.loops), np.int32)
                uvs = me.uv_layers.new(name=uvname)
                if uvs is None:
                    raise ValueError(f"{name} has no room for another uv map")
                read(me.loops, "vertex_index", li)
                each = at[li] if len(at) == len(vs) and len(at) != len(li) else at
                fill(uvs.data, "uv", each.astype(np.float32).ravel())
            if sharp and smooth:
                _activate(o)
                o.select_set(True)
                _ = bpy.ops.object.shade_smooth_by_angle(angle=math.radians(sharp))
                o.select_set(False)
            if isinstance(weights, str):
                weights = [(weights, np.arange(len(vs)), np.ones(len(vs)))]
            self.mesh_w.append(Skin(o, weights, outline, line, thick_w))
            o["layer"] = layer
            o["fine"] = 0 if name.startswith(("hand", "nail", "head")) else int(fine)
            self.objs.append(o)
            _creases(o, crease)
            return o

        def finish(self) -> bpy.types.Object:
            from common import toon

            rig = self._skeleton()
            for o in self.objs:
                # Tiny details can be excluded from the shadow caster in the material.
                transparent = o.name in _SHELL_NAMES or o.name.endswith(_SHELL_SUFFIXES)
                if transparent and not find(o.vertex_groups, "_shell"):
                    o.vertex_groups.new(name="_shell").add(list(range(len(mesh(o).vertices))), 1.0, "REPLACE")
            # rest position and rest normal: threads, slubs and patches of tone hang on them (toon.finish_group)
            for o in self.objs:
                me = mesh(o)
                at, up = vertex_field(me,"co"), vertex_field(me,"normal")
                if find(me.attributes, "flat"):
                    read(layer_of(me, "flat").data, "vector", at)
                    up = point_normals(at, me)
                for k, v in (("rest", at), ("rn", up)):
                    _named(me, k, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", v)
            # 1/radius of every place on her skin (toon group: red light reaches further round a finger than round a cheek)
            for o in self.objs:
                me = mesh(o)
                if any(m and m.name.startswith(("skin", "nail")) for m in me.materials):
                    _named(me, "kap", "FLOAT", "POINT").data.foreach_set("value", _roundness(me))
            for skin in self.mesh_w:
                _bind(skin, rig)
            dense(self.objs)
            toon.finish_all()
            toon.bind_head(rig)
            two_views(self.objs)
            rig["chains"] = [c.name for c in self.chains.values()]
            attach(rig, self.chains.values())
            for run in self.after:
                run(rig)
            return rig

        def _skeleton(self) -> bpy.types.Object:
            arm = bpy.data.armatures.new("RIG")
            rig = bpy.data.objects.new("RIG", arm)
            scene().collection.objects.link(rig)
            _activate(rig)
            _ = bpy.ops.object.mode_set(mode="EDIT")
            try:
                es = arm.edit_bones

                def lay(name: str, head: Row, tail: Row) -> bpy.types.EditBone:
                    e = es.new(name)
                    e.head = xyz(head)
                    e.tail = xyz(tail)
                    return e

                for b in self.bones:
                    e = lay(b.name, b.head, b.tail)
                    e.roll = b.roll
                    if b.parent:
                        e.parent = es[b.parent]
                for b in self.chain_bones():
                    lay(b.name, b.head, b.tail).use_deform = True
            finally:
                _ = bpy.ops.object.mode_set(mode="OBJECT")
            for b in pose(rig).bones:
                b.rotation_mode = "QUATERNION"
            return rig


if NATIVE:
    def _activate(o: bpy.types.Object) -> None:
        if (view := bpy.context.view_layer) is None:
            raise RuntimeError("Blender has no view layer")
        view.objects.active = o

    def _named(me: bpy.types.Mesh, name: str, kind: Kind, domain: Domain) -> Layer:
        return layer_of(me, name) if find(me.attributes, name) else layer(me, name, kind, domain)

    from common.mesh_io import vertex_field

    def _roundness(me: bpy.types.Mesh) -> F32:
        n = len(me.vertices)
        ps = vertex_field(me,"co").reshape(-1, 3).astype(float)
        nn = vertex_field(me,"normal").reshape(-1, 3).astype(float)
        es = np.empty(len(me.edges) * 2, np.int32)
        read(me.edges, "vertices", es)
        i, j = es.reshape(-1, 2).T
        d = ps[j] - ps[i]
        k = ((nn[j] - nn[i]) * d).sum(1) / ((d * d).sum(1) + 1e-12)
        c = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
        ks = (np.bincount(i, k, n) + np.bincount(j, k, n)) / np.maximum(c, 1)
        for _ in range(6):
            ks = 0.5 * ks + 0.5 * (np.bincount(i, ks[j], n) + np.bincount(j, ks[i], n)) / np.maximum(c, 1)
        return np.clip(np.abs(ks), 8, 130).astype(np.float32)

    def _bind(skin: Skin, rig: bpy.types.Object) -> None:
        """Let a mesh follow its bones and draw its ink line."""
        from common import toon

        o, tw = skin.o, skin.thick_w
        for bn, idx, w in skin.weights:
            g = find(o.vertex_groups, bn) or o.vertex_groups.new(name=bn)
            if np.allclose(w, 1.0):
                g.add([int(i) for i in idx], 1.0, "REPLACE")
            else:
                for i, x in zip(idx, w, strict=True):
                    g.add([int(i)], float(x), "ADD")
        o.parent = rig
        if drawn := mesh(o).has_custom_normals:
            drawn_normals(o)
        m = exact(o.modifiers.new("Armature", "ARMATURE"), bpy.types.ArmatureModifier)
        m.object = rig
        m.use_deform_preserve_volume = False
        if fine := int(o.get("fine", 1)):
            d = exact(o.modifiers.new("Fine", "SUBSURF"), bpy.types.SubsurfModifier)
            d.levels = 0
            d.render_levels = fine
            d.boundary_smooth = "PRESERVE_CORNERS"
            d.uv_smooth = "PRESERVE_BOUNDARIES"
            d.use_limit_surface = False
            d.show_viewport = False
            d.use_custom_normals = drawn
        if not skin.outline:
            return
        if tw is not None:
            g = o.vertex_groups.new(name="_line")
            for i, x in enumerate(tw):
                g.add([int(i)], float(x), "REPLACE")
        line = skin.line
        if line == "line":
            if o.name.startswith(("hand", "nail", "neck", "ear")):
                line = "skin"
            elif o.name.startswith("head"):
                line = "face"
        toon.outline(o, skin.outline, "_line" if tw is not None else None, line, push=push_of(o.name))

    def dense(objs: Iterable[bpy.types.Object]) -> None:
        """these keep the subdivision that every render gives them in their own mesh: round outlines in the solid view
        too, and the same picture"""
        these = [o for o in objs if o.name in DENSE and find(o.modifiers, "Fine")]
        if not these:
            return
        # Restore modifier visibility before releasing any of their data blocks.
        seen = {m: m.show_viewport for o in these for m in o.modifiers}
        try:
            for m in seen:
                m.show_viewport = m.name == "Fine"
                if isinstance(m, bpy.types.SubsurfModifier) and m.name == "Fine":
                    m.levels = m.render_levels
            refresh()
            dg = bpy.context.evaluated_depsgraph_get()
            fine = [
                bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg) for o in these
            ]
        finally:
            for m, on in seen.items():
                m.show_viewport = on
        for o, me in zip(these, fine, strict=True):
            old = mesh(o)
            name = old.name
            o.data = me
            bpy.data.meshes.remove(old)
            me.name = name
            o.modifiers.remove(o.modifiers["Fine"])

    def point_normals(p: F32, me: bpy.types.Mesh) -> F32:
        """normals of a mesh whose points lie at p (x, y, z of one after the other)"""
        k = exact(me.copy(), bpy.types.Mesh)
        fill(k.vertices, "co", p)
        k.update()
        r = vertex_field(k,"normal")
        bpy.data.meshes.remove(k)
        return r

    def drawn_normals(o: bpy.types.Object) -> None:
        """The normals the drawing is lit with (a face without nose and eyes, calm hands) come from a modifier instead of
        the mesh: the mesh itself keeps the normals of its real form, which is what the solid view shows."""
        me = mesh(o)
        q = np.empty(len(me.loops) * 3, np.float32)
        read(me.corner_normals, "vector", q)
        fill(layer(me, "dn", "FLOAT_VECTOR", "CORNER").data, "vector", q)
        me.attributes.remove(me.attributes["custom_normal"])
        # the drawn face lies on a calm canvas, not on the sculpture (head.canvas)
        _ = nodes_modifier(o, _drawn_group(flat=find(me.attributes, "flat") is not None), "Drawn")

    def _drawn_group(flat: bool) -> bpy.types.NodeTree:
        name = "OpusDrawnFlat" if flat else "OpusDrawn"
        if old := find(bpy.data.node_groups, name):
            return old
        g = geometry_group(name)
        _ = plug(g, "Geometry", "NodeSocketGeometry")
        _ = plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
        gi, go = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
        a = setup(g.nodes.new("GeometryNodeInputNamedAttribute"), data_type="FLOAT_VECTOR")
        put(a.inputs[0], "dn")
        n = setup(g.nodes.new("GeometryNodeSetMeshNormal"), mode="TANGENT_SPACE", domain="CORNER")
        form = gi.outputs[0]
        if flat:
            c = setup(g.nodes.new("GeometryNodeInputNamedAttribute"), data_type="FLOAT_VECTOR")
            put(c.inputs[0], "flat")
            p = g.nodes.new("GeometryNodeSetPosition")
            _ = g.links.new(form, p.inputs["Geometry"])
            _ = g.links.new(c.outputs[0], p.inputs["Position"])
            form = p.outputs[0]
        _ = g.links.new(form, n.inputs[0])
        _ = g.links.new(a.outputs[0], next(i for i in n.inputs if i.type == "VECTOR"))
        # tells the material that the mesh has them now
        on = setup(g.nodes.new("GeometryNodeStoreNamedAttribute"), data_type="FLOAT", domain="POINT")
        put(on.inputs["Name"], "drawn")
        put(next(i for i in on.inputs if i.name == "Value" and i.type == "VALUE"), 1.0)
        _ = g.links.new(n.outputs[0], on.inputs["Geometry"])
        _ = g.links.new(on.outputs[0], go.inputs[0])
        return g

    def two_views(objs: Sequence[bpy.types.Object]) -> None:
        """The live view (material preview) shows her drawn, the solid view shows the bare meshes, without any switch: in
        the solid view the colour of a material is its display colour, and what is only a line has none at all. The
        modifier `Drawn` works in renders only; in the live view the face takes its normals from the attribute
        (face.live_normal)."""
        for m in {m for o in objs for m in mesh(o).materials if m}:
            line = m.name.startswith(("LINE", "HAIR_INK")) or m.name == "skin"  # skin: the caster inside her head
            m.diffuse_color = (0.8, 0.8, 0.8, 0.0 if line else 1.0)
        for o in objs:
            for m in o.modifiers:
                if m.name == "Drawn":
                    m.show_viewport = False

    def _creases(o: bpy.types.Object, deg: float | None = None) -> None:
        """edges that are meant to be edges (corset rims, piping, soles, hems) stay crisp under subdivision"""
        if deg is None:
            deg = 0.0 if any(n in o.name.lower() for n in SOFT) else CREASE
        if not deg:
            return
        import bmesh

        me = mesh(o)
        bm = bmesh.new()
        bm.from_mesh(me)
        c = math.radians(deg)
        val = np.zeros(len(bm.edges), np.float32)
        for i, e in enumerate(bm.edges):
            if len(e.link_faces) == 2 and e.calc_face_angle(0) > c:
                val[i] = 0.85
        bm.free()
        if val.any():
            _named(me, "crease_edge", "FLOAT", "EDGE").data.foreach_set("value", val)


# hair-lock section: flat lens with a soft ridge
LENS: Final[list[tuple[float, float]]] = [
    (-1, 0),
    (-0.6, 0.42),
    (0, 0.62),
    (0.6, 0.42),
    (1, 0),
    (0.6, -0.38),
    (0, -0.5),
    (-0.6, -0.38),
]
ROUND: Final[list[tuple[float, float]]] = [
    (math.cos(2 * math.pi * k / 10), math.sin(2 * math.pi * k / 10)) for k in range(10)
]
