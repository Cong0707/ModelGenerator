from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini V6 服装绘制接入层：在全部几何完成之后、ctx.finish() 之前调用 install(ctx)。

    它做什么
    --------
    1. 盘点 ctx.objs 上实际使用的主材质，只接管衣物布料/蕾丝/缎面/皮革/针织等色层：
       `gm_top_*`、`gm_sleeve_*`、`GemSk_*`、`gem_shoe_*`（排除纯金/宝石/珠宝/滚边缝线等私有材质，规则见
       paint_v6_tex._skip_name；v6-shoes 私有的 gem_thigh_lace_*、gem_shoe_stitch、gem_shoe_gold_bright/deep、
       gem_shoe_gloss、gem_shoe_gem_* 一律不碰）。
    2. 读取现有材质 TOON 节点里未链接的 Base/Shade 作为色系输入（渐变/虹彩材质回退到名字表），
       交给 paint_v6_tex 生成 2K（hero 两件 4K）的原创 lit / shade / height 贴图（缓存到 cache/textile/tex/）。
    3. 以原名称重建该材质：toon.toon(image, shade_image, 同色系 base/shade, 轻量 silk / gloss / relief)，
       用 ID.user_remap 把材质槽切到新材质并移除旧材质。主材质名保持不变，材质槽顺序、UV、顶点、拓扑、权重、
       对象名一律不动。
    4. 只接图像贴图与轻量材质参数，不覆盖已有 image 的材质（除非 force=True），并注册 costume_fx.hook(ctx)
       让金线浮雕在 ctx.finish() 里应用。

    UV 约定（与各衣物模块确认，详见 paint_v6_tex 模块 docstring）
    ------------------------------------------------------------
    - 主 `UV` 层：u=横向/环向 0..1，v=沿布长 0..1；上装 v 由下摆→领口、钟袖 v 由肩→袖口、裙 v 由腰→下摆、
      袜/鞋按 v6-shoes 约定。
    - 不写顶点、不改 UV 值；只读对象名/材质槽/TOON 节点。
    """

    from dataclasses import replace
    import json
    import os
    from pathlib import Path
    import time
    from typing import Any, Final, Iterable, Mapping, Sequence

    from . import paint_v6_tex as tex
    from common import costume_fx, toon

    import bpy

    SCHEMA: Final[str] = "gemini-paint-v6"
    # 默认给两件面积最大的主布面 4K，其余全部 2K；可用 install(hero=...) 或环境变量 GEMINI_PAINT_V6_HERO 覆盖。
    DEFAULT_HERO: Final[tuple[str, ...]] = ("gm_top_midnight", "GemSk_Midnight")


    def _linear_to_srgb(c: float) -> float:
        c = max(0.0, min(1.0, float(c)))
        return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


    def _srgb_hex(rgb_linear: Sequence[float]) -> str:
        return "#" + "".join(f"{int(round(_linear_to_srgb(v) * 255.0)):02X}" for v in rgb_linear[:3])


    def _context_parts(ctx: Any) -> tuple[Any, list[Any]]:
        """同时接受 制作上下文和兼容的材质接口。"""
        base = getattr(ctx, "base", ctx)
        objs = list(getattr(base, "objs", []) or [])
        if not objs:
            objs = list(getattr(ctx, "objs", []) or [])
        return base, objs


    def _inventory(objs: Sequence[Any]) -> tuple[dict[str, Any], dict[str, list[str]]]:
        mats: dict[str, Any] = {}
        usage: dict[str, list[str]] = {}
        for o in objs:
            if getattr(o, "type", None) != "MESH":
                continue
            for slot in getattr(o, "material_slots", ()):
                m = slot.material
                if m is None:
                    continue
                mats.setdefault(m.name, m)
                usage.setdefault(m.name, []).append(o.name)
        return mats, usage


    def _toon_node(mat: Any) -> Any:
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            return None
        return nt.nodes.get("TOON")


    def _toon_colors(mat: Any) -> dict[str, tuple[str, str]]:
        """读 TOON 节点未链接的 Base/Shade（线性）→ sRGB 十六进制；已链接或缺失则返回空，走名字表回退。"""
        g = _toon_node(mat)
        if g is None:
            return {}
        bi, si = g.inputs.get("Base"), g.inputs.get("Shade")
        if bi is None or si is None or bi.is_linked or si.is_linked:
            return {}
        try:
            b = tuple(float(v) for v in bi.default_value[:3])
            s = tuple(float(v) for v in si.default_value[:3])
        except (TypeError, ValueError):
            return {}
        return {mat.name: (_srgb_hex(b), _srgb_hex(s))}


    def _has_linked_image(mat: Any) -> bool:
        """TOON 的 Base/Shade 上游是否已经接了图像贴图（例如 top_paint.mat 的成品画布）。"""
        nt = getattr(mat, "node_tree", None)
        g = _toon_node(mat)
        if nt is None or g is None:
            return False
        seen: set[int] = set()
        stack: list[Any] = []
        for name in ("Base", "Shade"):
            sock = g.inputs.get(name)
            if sock is not None and sock.is_linked:
                stack.extend(link.from_node for link in sock.links)
        steps = 0
        while stack and steps < 400:
            node = stack.pop()
            steps += 1
            if node.as_pointer() in seen:
                continue
            seen.add(node.as_pointer())
            if isinstance(node, bpy.types.ShaderNodeTexImage):
                return True
            for inp in node.inputs:
                for link in inp.links:
                    stack.append(link.from_node)
        return False


    def _look(rec: tex.Recipe) -> dict[str, Any]:
        """每个画法族的 toon 参数（阈值 / 高光 / 边缘 / 缎光 / 抛光 / 浮雕）；数值沿用顶涂 IVK/BKK/SINGLE 语言。"""
        style = rec.style
        single = rec.part == "sleeve" or style in ("flounce", "flounce_under")
        rim_depth = 0.22 if single else 0.06
        look: dict[str, Any] = {
            "threshold": 0.20, "spec": 0.05, "spec_col": "#CFC8FF", "spec_size": 0.88,
            "cast": 1.0, "rim": 0.90, "rim_depth": rim_depth, "tones": toon.CLOTH,
            "silk": None, "gloss": None, "relief": False,
        }
        if style == "midnight":
            look.update(spec=0.09, spec_col="#B8B0FF", rim=0.94,
                        silk=dict(wide="#6E66BC", peak="#BDB4FF", broad=0.27, narrow=0.16, shade=0.41, thread=0.16,
                                  wave=0.07, band=0.30, flat=0.50, keep="rich", a_wide=(0.42, 0.58),
                                  a_narrow=(0.18, 0.28), edge=(0.22, 0.86)),
                        relief=True)
        elif style == "ivory":
            look.update(threshold=0.21, spec=0.04, spec_col="#FFFFFF", cast=1.0, rim=0.95,
                        silk=dict(wide=None, broad=0.10, narrow=0.12, shade=0.42, thread=0.42, wave=0.05, band=0.07,
                                  flat=0.82, a_wide=(0.42, 0.60), a_narrow=(0.18, 0.30), edge=(0.30, 0.74)),
                        relief=True)
        elif style == "orchid":
            look.update(threshold=0.19, spec=0.16, spec_col="#FFD6FF", rim=0.90,
                        silk=dict(wide="#E2A8FF", peak="#F8D8FF", broad=0.38, narrow=0.20, shade=0.44, thread=0.14,
                                  wave=0.07, band=0.27, flat=0.50, keep="rich", a_wide=(0.42, 0.58),
                                  a_narrow=(0.18, 0.28), edge=(0.20, 0.85)),
                        relief=True)
        elif style == "sky":
            look.update(spec=0.09, spec_col="#EAF6FF", rim=0.92,
                        silk=dict(wide="#CDE7FF", peak="#F5FCFF", broad=0.27, narrow=0.15, shade=0.42, thread=0.15,
                                  wave=0.07, band=0.30, flat=0.55, keep="rich", a_wide=(0.42, 0.58),
                                  a_narrow=(0.18, 0.28), edge=(0.22, 0.86)),
                        relief=False)
        elif style == "lilac":
            look.update(spec=0.05, rim=0.75, cast=0.85,
                        silk=dict(wide=None, broad=0.07, narrow=0.10, shade=0.42, thread=0.24, wave=0.05, band=0.06,
                                  flat=0.85, a_wide=(0.42, 0.60), a_narrow=(0.18, 0.30), edge=(0.30, 0.74)))
        elif style in ("lining_dark", "lilac_lining", "lining_light"):
            look.update(spec=0.02, rim=0.62, cast=0.85,
                        silk=dict(wide=None, broad=0.06, narrow=0.08, shade=0.44, thread=0.22, wave=0.05, band=0.05,
                                  flat=0.85, a_wide=(0.42, 0.60), a_narrow=(0.18, 0.30), edge=(0.30, 0.74)))
        elif style in ("flounce", "flounce_under"):
            look.update(threshold=0.21, spec=0.03, spec_col="#FFFFFF", cast=1.0, rim=0.95, rim_depth=0.26,
                        silk=dict(wide=None, broad=0.075, narrow=0.095, shade=0.42, thread=0.42, wave=0.05, band=0.06,
                                  flat=0.85, a_wide=(0.42, 0.60), a_narrow=(0.18, 0.30), edge=(0.30, 0.74)),
                        relief=True)
        elif style == "night_gradient":
            look.update(spec=0.09, spec_col="#CFC6FF", rim=0.94,
                        silk=dict(wide="#7A72C8", peak="#C6BEFF", broad=0.26, narrow=0.16, shade=0.41, thread=0.16,
                                  wave=0.07, band=0.30, flat=0.50, keep="rich", a_wide=(0.42, 0.58),
                                  a_narrow=(0.18, 0.28), edge=(0.22, 0.86)),
                        relief=True)
        elif style == "orchid_gradient":
            look.update(spec=0.16, spec_col="#F6D2FF", rim=0.90,
                        silk=dict(wide="#E2A8FF", peak="#F8D8FF", broad=0.36, narrow=0.19, shade=0.44, thread=0.14,
                                  wave=0.07, band=0.26, flat=0.50, keep="rich", a_wide=(0.42, 0.58),
                                  a_narrow=(0.18, 0.28), edge=(0.20, 0.85)),
                        relief=True)
        elif style in ("knit", "cuff"):
            look.update(threshold=0.18, spec=0.04, spec_col="#FFFFFF", cast=0.92, rim=0.72,
                        silk=dict(wide=None, broad=0.08, narrow=0.10, shade=0.42, thread=0.46, wave=0.05, band=0.06,
                                  flat=0.80, a_wide=(0.42, 0.60), a_narrow=(0.18, 0.30), edge=(0.30, 0.74)),
                        relief=True)
        elif style == "leather":
            # 抛光皮：全01 里 spec+gloss 的宽高光在鞋头成片过曝（呈肤色块）。改为低强度镜面 + 高粗糙度反光，
            # 深靛底色保留，高光只做细窄的容光。
            look.update(threshold=0.18, spec=0.20, spec_col="#B8B0FF", spec_size=0.90, cast=1.0, rim=0.62,
                        tones=toon.Tones(contact=0.6),
                        silk=dict(wide=None, broad=0.06, narrow=0.10, shade=0.46, thread=0.0, wave=0.05, band=0.12,
                                  a_wide=(0.50, 0.50), a_narrow=(0.20, 0.24), edge=(0.10, 0.95)),
                        gloss=dict(amount=0.055, color="#A9A0FF", rough=0.40, aniso=0.0),
                        relief=True)
        elif style == "strap":
            look.update(spec=0.12, spec_col="#FAD7FF", spec_size=0.88, cast=1.0, rim=0.82,
                        silk=dict(wide="#F0C4FF", peak="#FFE6FF", broad=0.32, narrow=0.18, shade=0.44, thread=0.12,
                                  wave=0.07, band=0.25, flat=0.52, keep="rich", a_wide=(0.42, 0.58),
                                  a_narrow=(0.18, 0.28), edge=(0.20, 0.85)),
                        relief=True)
        elif style == "satin_plain":
            look.update(threshold=0.19, spec=0.16, spec_col="#CFC5FF", rim=0.90,
                        silk=dict(wide="#6E66BC", peak="#BDB4FF", broad=0.34, narrow=0.20, shade=0.42, thread=0.16,
                                  wave=0.06, band=0.30, flat=0.50, keep="rich", a_wide=(0.42, 0.58),
                                  a_narrow=(0.18, 0.28), edge=(0.22, 0.86)),
                        relief=True)
        elif style == "opal":
            look.update(threshold=0.17, spec=0.24, spec_col="#F2F6FF", spec_size=0.88, cast=0.92, rim=0.80,
                        tones=toon.Tones(contact=0.5),
                        gloss=dict(amount=0.10, color="#D6E6FF", rough=0.30, aniso=0.0),
                        relief=False)
        elif style == "welt":
            look.update(threshold=0.17, spec=0.22, spec_col="#FFE6FA", cast=0.92, rim=0.82,
                        gloss=dict(amount=0.06, color="#FFDDF4", rough=0.34, aniso=0.0),
                        relief=False)
        return look


    def _free_name(stem: str) -> str:
        n = stem
        i = 1
        while bpy.data.materials.get(n) is not None:
            i += 1
            n = f"{stem}_{i}"
        return n


    def _rebuild(old: Any, rec: tex.Recipe, info: Mapping[str, Any], look: Mapping[str, Any]) -> Any:
        """以原名重建材质并把旧材质的所有引用重定向到新材质。返回新材质。"""
        name = old.name
        tmp = _free_name(f"{name}.__pv6_old__")
        old.name = tmp
        m = toon.toon(
            name=name,
            base=rec.base,
            shade=rec.shade,
            threshold=float(look["threshold"]),
            spec=float(look["spec"]),
            spec_col=str(look["spec_col"]),
            spec_size=float(look["spec_size"]),
            cast=float(look["cast"]),
            rim=float(look["rim"]),
            image=str(info["lit"]),
            shade_image=str(info["shd"]),
            uv="UV",
            tones=look["tones"],
            rim_depth=float(look["rim_depth"]),
        )
        if m is old:
            raise RuntimeError(f"paint_v6: toon.toon returned the old material for {name}")
        m["pv6_style"] = rec.style
        m["pv6_part"] = rec.part
        m["pv6_base"] = rec.base
        m["pv6_shade"] = rec.shade
        m["pv6_lit"] = str(info["lit"])
        m["pv6_shd"] = str(info["shd"])
        m["pv6_size"] = int(rec.size)
        if look.get("silk"):
            _ = toon.silk(m, **look["silk"])
        if look.get("gloss"):
            _ = toon.gloss(m, **look["gloss"])
        if rec.relief and info.get("height"):
            _ = costume_fx.relief(m, str(info["height"]), metal=True, base=str(info["lit"]))
        old.user_remap(m)
        if old.users == 0:
            bpy.data.materials.remove(old)
        return m


    def _norm_targets(targets: Iterable[str] | Mapping[str, str] | None) -> tuple[set[str] | None, dict[str, str]]:
        if targets is None:
            return None, {}
        if isinstance(targets, Mapping):
            return set(targets), {str(k): str(v) for k, v in targets.items()}
        return {str(n) for n in targets}, {}


    def _part_of(name: str) -> str:
        k = name.lower()
        if k.startswith("gm_top_"):
            return "top"
        if k.startswith("gm_sleeve_"):
            return "sleeve"
        if k.startswith("gemsk_"):
            return "skirt"
        if "platform" in k:
            return "platform"
        if "sock" in k or "lining" in k or "legwarmer" in k:
            return "sock"
        if "strap" in k or "band" in k or "garter" in k:
            return "band"
        if k.startswith("gem_thigh_"):
            return "band"
        return "shoe"


    def install(
        ctx: Any,
        targets: Iterable[str] | Mapping[str, str] | None = None,
        *,
        force: bool = False,
        rebuild_textures: bool = False,
        hero: Iterable[str] | None = None,
        out_dir: str | Path | None = None,
        manifest_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """在全部几何建好之后、ctx.finish() 之前调用。返回并写入统计（ctx.paint_v6 / manifest.json）。

        targets: None=自动发现全部衣物布料主材质；否则仅处理给定材质名（或 {材质名: 画法族} 覆盖）。
        force: 已有图像贴图的材质也接管；rebuild_textures: 忽略磁盘缓存重新绘制。
        hero: 4K 贴图的材质名集合（默认 gm_top_midnight / GemSk_Midnight，存在时）。
        """
        t0 = time.time()
        base, objs = _context_parts(ctx)
        mats, usage = _inventory(objs)
        only, style_override = _norm_targets(targets)
        out = Path(out_dir) if out_dir is not None else tex.TEX_DIR
        out.mkdir(parents=True, exist_ok=True)
        if hero is None:
            env_hero = os.environ.get("GEMINI_PAINT_V6_HERO", "")
            hero_set = {h.strip() for h in env_hero.split(",") if h.strip()} if env_hero else set(DEFAULT_HERO)
        else:
            hero_set = set(hero)
        entries: list[dict[str, Any]] = []
        rebuilt = 0
        relief_used = False
        touched_objects: set[str] = set()
        for name in sorted(mats):
            mat = mats[name]
            entry: dict[str, Any] = {"name": name, "objects": sorted(set(usage.get(name, [])))[:8]}
            if only is not None and name not in only:
                entry["status"] = "not_targeted"
                entries.append(entry)
                continue
            style_hint = style_override.get(name)
            if style_hint and style_hint not in tex.DRESSERS:
                entry["status"] = "error"
                entry["error"] = f"unknown style override {style_hint!r}"
                entries.append(entry)
                continue
            colors = _toon_colors(mat)
            rec = tex.recipe_for(name, colors, size=None, hero=(name in hero_set))
            if rec is None and only is not None and name in only and style_hint:
                cs = colors.get(name) or tex.KNOWN.get(name.lower())
                if cs is not None:
                    part = _part_of(name)
                    rec = tex.Recipe(name=name, style=style_hint, part=part, base=cs[0], shade=cs[1],
                                     size=tex.DEFAULT_SIZES.get(style_hint, 2048), seed=1, relief=False,
                                     extra=(("auto", True),))
            if rec is None:
                entry["status"] = "skip_by_name"
                entries.append(entry)
                continue
            if style_hint:
                rec = replace(rec, style=style_hint)
            if not force and _has_linked_image(mat):
                entry["status"] = "skip_existing_image"
                entry["style"] = rec.style
                entries.append(entry)
                continue
            look = _look(rec)
            rec = replace(rec, relief=bool(look["relief"]))
            entry.update({"style": rec.style, "part": rec.part, "size": rec.size, "base": rec.base, "shade": rec.shade,
                          "relief": rec.relief, "source": rec.source})
            try:
                info = tex.paint_recipe(rec, out, force=rebuild_textures)
                _ = _rebuild(mat, rec, info, look)
                rebuilt += 1
                relief_used = relief_used or bool(rec.relief)
                touched_objects.update(usage.get(name, []))
                entry["status"] = "painted"
                for key in ("lit", "shd", "height", "seconds", "cached", "lit_mean", "shd_mean", "gains",
                            "thread_cover", "metal_cover", "relief_range", "key"):
                    if key in info:
                        entry[key] = info[key]
            except Exception as exc:  # 单个材质失败不阻断其余材质，但记录错误交给 lead 审视
                entry["status"] = "error"
                entry["error"] = f"{type(exc).__name__}: {exc}"
            entries.append(entry)
        if relief_used:
            try:
                costume_fx.hook(base)
            except TypeError:
                costume_fx.hook(ctx)
        stats: dict[str, Any] = {
            "schema": SCHEMA,
            "seconds": round(time.time() - t0, 2),
            "objects": len(objs),
            "materials_seen": len(mats),
            "painted": rebuilt,
            "touched_objects": sorted(touched_objects),
            "texture_dir": str(out).replace("\\", "/"),
            "entries": entries,
            "statuses": {s: sum(1 for e in entries if e.get("status") == s) for s in sorted({str(e.get("status")) for e in entries})},
        }
        try:
            setattr(base, "paint_v6", stats)
        except Exception:
            pass
        gm = getattr(ctx, "gemini_manifest", None)
        if gm is not None and hasattr(gm, "parts"):
            gm.parts["paint_v6"] = stats
        # 默认统计写 cache/textile/manifest.json；局部冷测请传 manifest_path 或用环境变量指向别处，避免覆盖正式统计。
        custom = manifest_path
        manifest = Path(custom) if custom else tex.PAINT_ROOT / "manifest.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        _ = manifest.write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        return stats


    __all__ = ["SCHEMA", "DEFAULT_HERO", "install"]
