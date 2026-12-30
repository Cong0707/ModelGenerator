"""Compile one Python design and photograph the saved scene in a clean process."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess

from . import controls, foundation, registry
from .paths import BUILD, PROJECT, workspace


def describe(name, changes=None, matrix=False):
    spec, recipe = registry.load(name)
    params = controls.resolve(spec, changes or {}, matrix)
    out = workspace(name, controls.take(spec, params))
    foundation.prepare(spec, recipe.parameters(), params)
    layers = sorted(spec.pop("parameters"))
    if spec["foundation"]:
        spec["pose"] = "standard"
    return dict(spec, name=name, controls=asdict(params), layers=layers,
                location=(out / f"Model_{name}.blend").relative_to(PROJECT).as_posix())


def _flags(changes, matrix):
    flags = ["--matrix", matrix if isinstance(matrix, str) else "all"] if matrix else []
    for k, v in changes.items():
        if k == "hair":
            flags.append("--hair" if v else "--no-hair")
        else:
            flags.append("--" + k.replace("_", "-") + "=" + str(v))
    return flags


def _interpreter(name):
    if os.environ.get("MODELGEN_ALLOW_BUILD") != "YES":
        raise RuntimeError("需要显式授权才能进行后台制作")
    exe = Path(os.environ.get("MODELGEN_EXECUTABLE", ""))
    if not exe.is_absolute() or not exe.is_file():
        raise ValueError("指定独立宿主可执行文件的绝对路径")
    env = {k:v for k,v in os.environ.items() if k not in ("PYTHONPATH","PYTHONHOME","BLENDER_USER_SCRIPTS")}
    env.update(MODELGEN_PROFILE=name, PYTHONDONTWRITEBYTECODE="1")
    local = workspace(name)/"deps"
    if (local/"addons"/"modules").is_dir():
        if local.resolve()!=local:
            raise ValueError("依赖目录不能重定向")
        env["BLENDER_USER_SCRIPTS"]=str(local)
    return [str(exe),"-b","--factory-startup","--disable-autoexec"],env


def _run(cmd,env):
    result = subprocess.run(cmd,env=env,cwd=PROJECT,check=False)
    if result.returncode:
        raise RuntimeError(f"宿主退出码 {result.returncode}")


def _shoot(cmd,env,path,out,camera,expressions):
    args = [*cmd,str(path),"--python-exit-code","17","-P",str(PROJECT/"common"/"photography.py"),
            "--",out,*map(str,camera["center"]),str(camera["span"]),
            *map(str,camera["portrait"]),str(camera["detail"]),str(int(expressions))]
    _run(args, dict(env,MODELGEN_NATIVE="0"))


def compile_profile(name,pose=None,dry_run=False,*,reference=None,expressions=False, changes=None, matrix=False, inside=False, bald_head=False):
    changes = changes or {}
    if bald_head:
        changes = dict(changes, hair=False, outfit="underwear")
    recipe = describe(name, changes, matrix)
    if inside and recipe["controls"]["outfit"] != "full":
        raise ValueError("--inside 只用于默认穿衣工程，不要和 --undress 或 --matrix 同用")
    pose = pose or recipe["pose"]
    if pose not in ("standard","display"):
        raise ValueError("不支持的姿势")
    target = PROJECT / recipe["location"]
    out = target.parent
    out.mkdir(parents=True,exist_ok=True)
    if reference is not None:
        reference=reference.resolve(strict=True)
        if reference.suffix.casefold()!=".blend" or reference.is_relative_to(workspace(name)):
            raise ValueError("参照文件不能与当前编译目标重叠")
    if dry_run:
        # No parallel model. Return the same recipe/material sources that native uses.
        return dict(recipe,pose=pose,native=False)
    cmd,env = _interpreter(name)
    env["MODELGEN_TAKE"] = "" if out == workspace(name) else out.name
    _run([*cmd,"--python-exit-code","17","-P",str(PROJECT/"common"/"native_entry.py"),
          "--",name,pose,*_flags(changes,matrix),*(["--bald-head"] if bald_head else []),
          *(["--inside"] if inside else [])],dict(env,MODELGEN_NATIVE="1"))
    if not target.is_file() or not target.stat().st_size:
        raise RuntimeError("未生成目标工程")
    camera = json.loads((out / "assembly.json").read_text(encoding="utf8"))["camera"]
    _shoot(cmd,env,target,"renders",camera,expressions)
    if reference:
        _shoot(cmd,env,reference,"reference",camera,False)
    from .plates import make
    # 标题使用配方显示名，路径和调用标识仍使用包名。
    boards = make(recipe["label"], out, bool(reference), expressions)
    if bald_head or matrix == "all":
        from .head_sheet import assemble
        _shoot(cmd, env, target, "head_views", camera, False)
        boards.append(assemble(out / "head_views", workspace(name) / "debug_matrix"))
    if bald_head:
        from .head_sheet import stress
        boards += stress(out / "neck_frames", workspace(name) / "debug_matrix")
    if inside:
        from .plates import inside_page
        _shoot(cmd, env, target, "inside", camera, False)
        direct = BUILD / "_selftest" / "m6"
        if direct.resolve() != direct:
            raise ValueError("衣内摄影目录不可重定向")
        direct.mkdir(parents=True, exist_ok=True)
        boards.append(inside_page(recipe["label"], out, direct / f"{name}_inside.png"))
        from .fit_sheet import garment_page
        _shoot(cmd, env, target, "garment_views", camera, False)
        close = BUILD / "_selftest" / "m8"
        if close.resolve() != close:
            raise ValueError("服装审阅目录不可重定向")
        boards.append(garment_page(name, out / "garment_views", close))
    if matrix in ("seams", "fit"):
        from .fit_sheet import assemble
        boards += assemble(out / "fit_frames", workspace(name) / "debug_matrix")
    elif matrix == "styles":
        boards.extend((workspace(name) / "debug_matrix" / f).as_posix()
                      for f in ("archetype_6_matrix.png", "archetype_faces.png"))
    elif matrix:
        from .plates import matrix_pages
        boards += matrix_pages(out, workspace(name) / "debug_matrix")
    return dict(name=name,pose=pose,controls=recipe["controls"],output=recipe["location"],boards=boards)
