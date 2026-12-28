"""Bounded, import-free discovery and explicit local loading of one profile."""
from __future__ import annotations

import importlib
import keyword
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unicodedata

from .paths import PROJECT

RESERVED = {"common", "tools", "main", "tests", "docs", "data", "nul", "prn", "aux", "con",
            "numpy", "scipy", "pil", "cv2", "skia", "manifold3d", "bpy", "mathutils", "bmesh"}
RESERVED.update(f"{name}{n}" for name in ("com", "lpt") for n in range(1, 10))


def validate_name(name: str) -> str:
    if (not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_")
            or unicodedata.normalize("NFKC", name) != name or len(name) > 72
            or name.casefold() in RESERVED or name.casefold() in sys.stdlib_module_names):
        raise ValueError("角色名需使用中文或合法标识符，禁止路径、保留名和包名冲突")
    return name


def characters() -> list[str]:
    return sorted(p.name for p in PROJECT.iterdir() if not p.name.startswith(("_", "."))
                  and p.resolve() == p and p.is_dir() and (p / "character.py").is_file()
                  and (p / "__init__.py").is_file())


def profile(name: str) -> Path:
    root = PROJECT / validate_name(name)
    if name not in characters():
        raise ValueError(f"未注册角色：{name}；可先使用 list")
    for key in ("__init__.py", "character.py"):
        path = root / key
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"角色入口缺失或重定向：{key}")
    return root


def load(name: str):
    name = validate_name(name)
    root = profile(name)
    info = importlib.util.find_spec(name)
    if info is None or not info.origin or Path(info.origin).resolve() != root / "__init__.py":
        raise ImportError("同名包冲突或非本地源："+name)
    module = importlib.import_module(f"{name}.character")
    if Path(module.__file__).resolve() != root / "character.py":
        raise ImportError("角色入口越界")
    if not callable(getattr(module, "parameters", None)):
        raise ValueError("角色入口需提供内联参数表：" + name)
    spec = module.design()
    if not isinstance(spec,dict) or spec.get("pose") not in ("standard","display"):
        raise ValueError("角色必须声明有效姿态")
    for label,relative in spec.get("references",{}).items():
        p = root / relative
        if Path(relative).is_absolute() or p.resolve()!=p or not p.is_file() or not p.is_relative_to(root):
            raise ValueError("参考图越界或缺失："+label)
    return spec, module


def new(name: str, *, seed: str) -> Path:
    name = validate_name(name)
    target = PROJECT / name
    if any(p.name.casefold() == name.casefold() for p in PROJECT.iterdir()):
        raise FileExistsError(f"名字已存在：{name}")
    template = profile(seed)
    if any(p.resolve() != p for p in template.rglob("*")):
        raise ValueError("模板不能包含重定向链接")
    with tempfile.TemporaryDirectory(dir=PROJECT, prefix=".new-") as stage:
        tmp = Path(stage) / name
        # Copy the recipe (including its art tables) and its Python parts only.
        # Local reference images, caches and unrelated files are not template inputs.
        tmp.mkdir()
        for entry in ("__init__.py", "character.py"):
            shutil.copy2(template / entry, tmp / entry)
        for source in sorted((template / "parts").rglob("*.py")):
            dest = tmp / source.relative_to(template)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
        (tmp / "references").mkdir()
        if target.exists():
            raise FileExistsError(name)
        tmp.rename(target)
    return target
