"""Trusted factory-startup entry. Never search for an interpreter or import an external project."""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import sys


def register_package(root, name):
    init = root / name / "__init__.py"
    if not name.isidentifier() or init.resolve() != init or not init.is_file() or name in sys.modules:
        raise ImportError("无法唯一确定本地包: " + name)
    spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(init.parent)])
    if spec is None or spec.loader is None:
        raise ImportError(name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def main():
    if ("bpy" not in sys.modules or os.environ.get("MODELGEN_NATIVE") != "1"
            or os.environ.get("MODELGEN_ALLOW_BUILD") != "YES" or "--" not in sys.argv):
        raise RuntimeError("需显式授权，并从项目编译器进入独立空场景。")
    name, pose, *options = sys.argv[sys.argv.index("--")+1:]
    if name != os.environ.get("MODELGEN_PROFILE") or pose not in ("standard", "display"):
        raise ValueError("请求与装配环境不一致")
    root = Path(__file__).resolve().parent.parent
    register_package(root, "common")
    from common import controls, registry, host, design, foundation, production
    from common.paths import workspace
    registry.profile(name)
    register_package(root, name)
    spec, recipe = registry.load(name)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    controls.arguments(parser)
    args = parser.parse_args(options)
    params = controls.resolve(spec, controls.overrides(args), args.matrix)
    take = controls.take(spec, params)
    if take != os.environ.get("MODELGEN_TAKE", ""):
        raise ValueError("试装目录与实际配方不符")
    out = workspace(name, take)
    out.mkdir(parents=True,exist_ok=True)
    foundation.prepare(spec, recipe.parameters(), params)
    design.bind(spec)
    host.reset()
    production.assemble(spec, recipe, name, pose, out, matrix=args.matrix, head_review=args.bald_head,
                        garment_review=args.inside)


if __name__ == "__main__":
    main()
