"""Slot-local fabric overdye. Recipes own all colours, placement and finish settings."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from math import tau

from common.runtime import NATIVE


@dataclass(frozen=True, slots=True)
class Finish:
    settings: Mapping[str, float]
    sheen: float
    relief: tuple[float, float]
    gloss: float
    # Optional normal-space shade and periodic warp tint, both with lit/shade channels.
    fold: tuple[tuple[float, float, float, float], tuple[str, str]] | None = None
    warp: tuple[float, float, tuple[float, float], tuple[tuple[float, str], ...]] | None = None


@dataclass(frozen=True, slots=True)
class DyePlan:
    inks: Mapping[str, tuple[str, str, float, str]]
    finishes: Mapping[str, Finish]
    cuts: set[str]
    prefixes: tuple[str, ...]
    fades: Mapping[str, tuple[float, float]]
    packed: set[str]
    suffix: str
    marker: str
    maps: tuple[str, str, str]


if NATIVE:
    from common import toon


    def _maps(mat, keys):
        """Resolve the painter’s day/night inputs, even on a relocated project."""
        images = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
        lit, shade, required = keys
        for key in (lit, shade):
            filename = str(mat.get(key, "")).replace("\\", "/").split("/")[-1]
            image = next((n for n in images if filename and n.image.filepath.replace("\\", "/").endswith(filename)), None)
            if image is None and mat.get(required):
                raise ValueError(f"Missing painted input {key}: {mat.name}")
            yield image


    def _mix(mat, name: str, plan: DyePlan) -> None:
        lit, shade, amount, kind = plan.inks[name]
        finish = plan.finishes[kind]
        nt = mat.node_tree
        group = nt.nodes["TOON"]
        target = nt.nodes.get("RELIEF") or group
        b = toon.Builder(nt)
        day, night = _maps(mat, plan.maps)
        mask = day.outputs["Alpha"] if day and mat.get("rl_metal") else None
        gate = None
        if name in plan.fades:
            gate = b.ramp(b.sep(b.attr("rest"))[2], *plan.fades[name])
            mask = gate if mask is None else b.math("MULTIPLY", mask, gate)
        if finish.warp:
            turns, phase, mix, stops = finish.warp
            wave = b.math("COSINE", b.math("MULTIPLY_ADD", b.sep(b.uv())[0], turns * tau, phase))
            warp = toon.color_ramp(nt, b.math("MULTIPLY_ADD", wave, .5, .5), list(stops))
        if finish.fold:
            ramp, underside = finish.fold
            normal = b.n("ShaderNodeNewGeometry").outputs["Normal"]
            fold = b.ramp(b.sep(normal)[2], *ramp)
        for i, (channel, image, ink) in enumerate((("Base", day, lit), ("Shade", night, shade))):
            sock = target.inputs[channel]
            before = sock.links[0].from_socket if sock.is_linked else tuple(sock.default_value)
            base = b.mix(finish.sheen, image.outputs["Color"], before) if image is not None else before
            pigment = toon.lin(ink)
            if finish.warp:
                pigment = b.mix(mix[i], warp, pigment)
            result = b.mix(amount, base, pigment)
            if finish.fold:
                result = b.mix(fold, result, toon.lin(underside[i]))
            if mask is not None:
                result = b.mix(mask, before, result)
            result.node.label = kind + " / " + channel
            b.link(result, sock)

        # Edit only the instance. A partially dyed material keeps the original bump.
        for key, value in finish.settings.items():
            sock = group.inputs[key]
            if not sock.is_linked:
                if gate is None:
                    sock.default_value = value
                else:
                    b.link(b.math("MULTIPLY_ADD", gate, value - sock.default_value, sock.default_value), sock)
        if mat.get("relief") and gate is None:
            mat["rl_gain"], mat["rl_into"] = finish.relief
            if name in plan.packed and mat.get("rl_base"):
                mat["rl_base"] = mat["rl_base"].replace("\\", "/")
            for node, socket, key in (("RELIEF", "Gain", "rl_gain"), ("BUMP", "Into", "rl_into")):
                if (found := nt.nodes.get(node)) is not None:
                    found.inputs[socket].default_value = mat[key]
        if (gloss := nt.nodes.get("GLOSS_COLOR")) is not None:
            rgb = gloss.inputs[0]
            rgb.default_value = tuple(k * finish.gloss for k in rgb.default_value)
        mat[plan.marker] = name


    def apply_dyes(objects, plan: DyePlan) -> dict:
        """After remapping, split only sources with other live, protected uses.

        Full palettes may contain unreferenced slots. Count those separately;
        for a shared mesh a data-linked slot must never be rewritten in place.
        """
        dormant = Counter()
        slots = {}
        for ob in objects:
            if ob.type != "MESH":
                continue
            selected = ob.name in plan.cuts or ob.name.startswith(plan.prefixes)
            used = None
            for i, slot in enumerate(ob.material_slots):
                src = slot.material
                if not src or src.name not in plan.inks or src.get(plan.marker):
                    continue
                if used is None:
                    used = {poly.material_index for poly in ob.data.polygons}
                if i not in used:
                    dormant[src] += 1
                elif selected:
                    if slot.link == "DATA" and ob.data.users != 1:
                        raise ValueError(f"Cannot isolate shared mesh: {ob.name}")
                    slots.setdefault(src, []).append(slot)
        copies = {}
        for src, selected_slots in slots.items():
            mat = src
            if src.users - dormant[src] > len(selected_slots):
                mat = src.copy()
                mat.name = src.name + plan.suffix
                copies[src.name] = mat.name
                for slot in selected_slots:
                    slot.material = mat
            _mix(mat, src.name, plan)
        return {"dyes": sorted(m.name for m in slots), "isolated": copies,
                "slots": sum(map(len, slots.values()))}
