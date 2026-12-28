"""Python character production: build the editable asset, reopen it and take pictures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from common import controls, registry
from common.paths import PROJECT


def main(argv=None):
    parser = argparse.ArgumentParser(description="角色包管理与本地编译")
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("list", help="列出本地角色（不导入生产模块）")
    info = commands.add_parser("inspect", help="查看一个或全部角色的规格和生产步骤")
    info.add_argument("name", nargs="?")
    build = commands.add_parser("build", help="制作可编辑工程，独立重开后拍摄全身和面部")
    build.add_argument("name")
    build.add_argument("--pose", nargs="?", const="display", choices=("standard", "display"), help="不传按配置；单独传表示展示姿")
    build.add_argument("--dry-run", action="store_true", help="仅列出实际生产配方，不生成另一套试模")
    build.add_argument("--reference",type=Path,help="只读比对相机；不保存输入工程")
    build.add_argument("--expressions",action="store_true",help="附拍全部表情和首项复位")
    controls.arguments(build)
    commands.add_parser("new", help="从唯一独立示例创建纯 Python 角色").add_argument("name")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "list":
            for name in registry.characters():
                spec, _ = registry.load(name)
                print(f"{name}\t{spec['label']}\t{spec['version']}")
        elif args.cmd == "new":
            print("已创建：", registry.new(args.name, seed="example").relative_to(PROJECT))
        elif args.cmd == "inspect":
            from common.compiler import describe
            names = [args.name] if args.name else registry.characters()
            print(json.dumps({n: describe(n) for n in names}, ensure_ascii=False, indent=2))
        else:
            from common.compiler import compile_profile
            result = compile_profile(args.name, args.pose, args.dry_run, reference=args.reference,
                                     expressions=args.expressions, changes=controls.overrides(args), matrix=args.matrix, inside=args.inside,
                                     bald_head=args.bald_head)
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print("编译中止：", exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
