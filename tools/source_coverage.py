"""独立核算角色源码的可重建行，不导入工程，不运行样本。

从工程根目录运行：
  python -B -I tools/source_coverage.py --root . --out .build/统计
  python -B -I tools/source_coverage.py --root . --sample 角色=.build/外装/plate.md --sample 角色=.build/内装/plate.md --out .build/统计

报告只含一个 Python 围栏或为纯 Python，块内只有一次 ART_FLAT 或 ART_BASICS 字典赋值。
仅 Markdown 正文的独立行 <!-- measure: auto --> 声明自动测得；assisted 和无声明只对照。
同一角色、同一分区、同一模式只收一份完整报告，不拼接多次尝试的最佳行。
"""

import argparse
import ast
from collections import defaultdict
from html import escape
from io import StringIO
import json
import math
from pathlib import Path
import re
import tokenize


SECTIONS = {"flat": "ART_FLAT", "basics": "ART_BASICS"}
METHOD = [
    "分母为根下同时含 character.py 和 __init__.py 的角色包全部 .py，含各级 parts 与初始化。"
    "排除公共层、工具、文档、构建产物。按 str.splitlines() 数物理行；空白优先，纯注释按词法识别，"
    "文档字符串和尾注释前有代码的行归代码。百分比分别以物理行和代码行为分母，合计不平均百分比。",
    "只比对 parameters() 直接同名绑定的 ART_FLAT、ART_BASICS。只数承载字面值的物理行；"
    "容器空壳、独立括号、导入、绑定不计。元组须完整匹配，跨行只记含值的行。同行缺一字段即整行不计。",
    "自动同值与自动异值候选互斥：前者要求同行所有字段值相等（无容差），后者要求键齐且至少一值不同。"
    "图像上的渲染色受光照、阴影和色彩管理影响，不等于原始材质色；候选不计入精确复原。",
    "只信任 --sample 指定的角色归属和报告的 auto 声明。辅助、无声明、无样本均不计自动；不从源码补测。"
    "静态对照不能验证图片来源或排除手改；同值表示该样本可重建参数值，不证明历史作者、工时或造型质量。",
]


def packages(root):
    for path in sorted(root.iterdir()):
        if path.name.startswith((".", "_")) or path.name.casefold() in {"common", "tools", "docs", "models"}:
            continue
        if path.is_dir() and path.resolve() == path and all(
                (path / file).is_file() for file in ("__init__.py", "character.py")):
            yield path.name


def scripts(folder):
    for path in sorted(folder.iterdir()):
        if path.name.casefold() == ".build":
            continue
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"不能核实重定向路径：{path}")
        if path.is_dir():
            yield from scripts(path)
        elif path.suffix == ".py" and path.is_file():
            yield path


def classify(text):
    kinds = ["code" if line.strip() else "blank" for line in text.splitlines()]
    for token in tokenize.generate_tokens(StringIO(text).readline):
        if token.type == tokenize.COMMENT and not token.line[:token.start[1]].strip():
            kinds[token.start[0] - 1] = "comment"
    return kinds


def totals(items):
    columns = ("physical", "code", "comment", "blank", "auto_exact", "auto_candidate")
    result = {k: sum(item[k] for item in items) for k in columns}
    for key in ("auto_exact", "auto_candidate"):
        for base in ("physical", "code"):
            result[f"{key}_pct_{base}"] = round(100 * result[key] / result[base], 6) if result[base] else None
    return result


def count(kinds, hits=()):
    return totals([dict(physical=len(kinds), code=kinds.count("code"), comment=kinds.count("comment"),
                        blank=kinds.count("blank"), auto_exact=hits.count("auto_exact"),
                        auto_candidate=hits.count("auto_candidate"))])


def assignment(node):
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    return None


def entries(node):
    if not isinstance(node, ast.Dict):
        raise ValueError("需要字典字面量")
    seen = set()
    for key, value in zip(node.keys, node.values):
        name = key.value if isinstance(key, ast.Constant) else None
        if not isinstance(name, str) or not name.isidentifier() or name in seen:
            raise ValueError(f"第 {value.lineno} 行：键必须是唯一的标识符字符串，不支持展开")
        seen.add(name)
        yield key, value


def literal(node):
    if isinstance(node, ast.Constant):
        if type(node.value) in (str, int, bool) or node.value is None:
            return node.value
        if type(node.value) is float and math.isfinite(node.value):
            return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        number = literal(node.operand)
        if isinstance(node.operand, ast.Constant) and type(number) in (int, float):
            return -number if isinstance(node.op, ast.USub) else number
    if isinstance(node, (ast.Tuple, ast.List)):
        seq = [literal(item) for item in node.elts]
        return tuple(seq) if isinstance(node, ast.Tuple) else seq
    raise ValueError(f"第 {node.lineno} 行：不是支持的有限字面值")


def fields(node, prefix):
    result = {}
    for token, value in entries(node):
        key = prefix + "." + token.value
        if isinstance(value, ast.Dict):
            result.update(fields(value, key))
        else:
            # 负号、键、换行括号均不是另一个可复原的值。
            lines = sorted({part.lineno for part in ast.walk(value) if isinstance(part, ast.Constant)})
            result[key] = {"value": literal(value), "key_line": token.lineno, "lines": lines}
    return result


def measured_field(key, value):
    """只允许实际报告能给出的形状；不将其它同名常量或补填的裁剪表视为观测。"""
    def color(v):
        return isinstance(v, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", v) is not None

    if key in {"ART_BASICS.top", "ART_BASICS.top_shadow", "ART_BASICS.bottom", "ART_BASICS.bottom_shadow"}:
        return color(value)
    if key in {"ART_FLAT.waist_z", "ART_FLAT.skirt_length", "ART_FLAT.hem_width", "ART_FLAT.sleeve_diameter"}:
        return type(value) in (int, float) and value > 0 and (key != "ART_FLAT.waist_z" or value <= 1)
    if not isinstance(value, tuple) or len(value) != 3:
        return False
    if key in {"ART_FLAT.tones.top", "ART_FLAT.tones.skirt", "ART_FLAT.tones.trim"}:
        return all(color(v) for v in value)
    if re.fullmatch(r"ART_FLAT[.]mounts[.]pin_[0-9]{2,}", key):
        return all(type(v) in (int, float) for v in value) and 0 <= value[1] <= 1 and value[2] > 0
    return False


def read_sample(file):
    text = file.read_text(encoding="utf-8-sig")
    mode = "unmarked"
    if file.suffix.lower() == ".md":
        lines = text.splitlines()
        fences = [i for i, s in enumerate(lines) if s.strip().startswith(("```", "~~~"))]
        if (len(fences) != 2 or lines[fences[0]].strip().lower() not in ("```python", "```py")
                or lines[fences[1]].strip() != "```"):
            raise ValueError("需要且仅允许一个完整的 Python 围栏")
        start, end = fences
        markers = [s.strip() for s in lines[:start] + lines[end + 1:] if s.strip().startswith("<!-- measure:")]
        if markers:
            allowed = {"<!-- measure: auto -->": "auto", "<!-- measure: assisted -->": "assisted"}
            if len(markers) != 1 or markers[0] not in allowed:
                raise ValueError("报告的测量声明重复或不明确")
            mode = allowed[markers[0]]
        text = "\n" * (start + 1) + "\n".join(lines[start + 1:end])
    elif file.suffix.lower() != ".py":
        raise ValueError("样本必须是 .md 或纯 .py 报告")
    body = ast.parse(text, filename=str(file)).body
    name = assignment(body[0]) if len(body) == 1 else None
    if name not in SECTIONS.values():
        raise ValueError("样本仅允许一次 ART_FLAT 或 ART_BASICS 字典赋值")
    data = fields(body[0].value, name)
    for key, field in data.items():
        if not measured_field(key, field["value"]):
            raise ValueError(f"不支持或不完整的测量字段：{key}，缺测请省略")
    return {"file": file.as_posix(), "mode": mode, "symbol": name, "fields": data}


def samples_by_role(root, roles, specs):
    reports = defaultdict(list)
    seen = []
    for spec in specs:
        name, sep, raw = spec.partition("=")
        if not sep or not raw or name not in roles:
            raise ValueError(f"需要已发现的角色名=报告路径：{spec}")
        path = (root / raw).resolve(strict=True)
        if any(path.samefile(previous) for previous in seen):
            raise ValueError(f"不能重复或跨角色复用同一份报告：{raw}")
        seen.append(path)
        try:
            sample = read_sample(path)
        except ValueError as exc:
            raise ValueError(f"{raw}：{exc}") from exc
        sample["file"] = Path(raw).as_posix()
        if any((s["symbol"], s["mode"]) == (sample["symbol"], sample["mode"]) for s in reports[name]):
            raise ValueError(f"同角色同表同模式不接受多份报告：{spec}")
        reports[name].append(sample)
    return reports


def bindings(tree):
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "parameters"]
    if len(functions) != 1 or any(isinstance(n, ast.Name) and n.id == "parameters"
                                  and isinstance(n.ctx, (ast.Store, ast.Del)) for n in ast.walk(tree)):
        raise ValueError("未找到唯一的 parameters()")
    fn = functions[0]
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    args = fn.args
    if (fn.decorator_list or args.args or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
            or len(body) != 1 or not isinstance(body[0], ast.Return)):
        raise ValueError("parameters() 不是无参直接返回的字典")
    return {key.value: value for key, value in entries(body[0].value)}


def target_tables(tree, notes):
    try:
        mapping = bindings(tree)
    except ValueError as exc:
        notes.append(str(exc))
        return {}
    tables = {}
    for key, symbol in SECTIONS.items():
        ref = mapping.get(key)
        definitions = [s for s in tree.body if assignment(s) == symbol]
        if not definitions and ref is None:
            continue
        if len(definitions) != 1 or not isinstance(ref, ast.Name) or ref.id != symbol:
            notes.append(f"{symbol} 未唯一定义并直接绑定到 {key}，不计")
            continue
        stmt = definitions[0]
        if any(isinstance(n, ast.Name) and n.id == symbol and n not in (ref, stmt.targets[0])
               for n in ast.walk(tree)):
            notes.append(f"{symbol} 有额外引用，无法排除重新赋值或修改，不计")
            continue
        try:
            data = fields(stmt.value, symbol)
        except ValueError as exc:
            notes.append(f"{symbol} 不计：{exc}")
            continue
        tables[symbol] = dict(start=stmt.lineno, end=stmt.end_lineno, binding=ref.lineno, fields=data)
    return tables


def compare(sample, target, shared):
    supplied = sample["fields"]
    sample["unused"] = sorted(supplied.keys() - target.keys())
    data_lines = {n for field in target.values() for n in field["lines"]}
    rows = defaultdict(list)
    for key, source in target.items():
        other = supplied.get(key)
        equal = None
        if other is not None and measured_field(key, source["value"]):
            equal = source["value"] == other["value"]
        # 同行已开始的下一个字段也必须齐全；单独的键或括号仍不能贡献行数。
        for line in (set(source["lines"]) | {source["key_line"]}) & data_lines:
            rows[line].append(dict(path=key, source=source["value"], sample=other, equal=equal))
    sample["lines"] = []
    for line, values in sorted(rows.items()):
        if line in shared or any(v["equal"] is None for v in values):
            status = "incomplete"
        elif all(v["equal"] for v in values):
            status = "equal"
        else:
            status = "different"
        sample["lines"].append(dict(line=line, status=status, fields=values))


def analyze(root, name, samples):
    folder = root / name
    paths = list(scripts(folder))
    entry = folder / "character.py"
    text = entry.read_text(encoding="utf-8-sig")
    tree = ast.parse(text, filename=str(entry))
    notes = []
    tables = target_tables(tree, notes)
    shared = {a.end_lineno for a, b in zip(tree.body, tree.body[1:]) if a.end_lineno == b.lineno}
    hits = {}
    for sample in samples:
        symbol = sample["symbol"]
        sample["source"] = entry.relative_to(root).as_posix()
        if symbol not in tables:
            notes.append(f"{symbol} 无可核对的同名绑定表，报告仅存档")
        compare(sample, tables.get(symbol, {}).get("fields", {}), shared)
        if sample["mode"] == "auto":
            for row in sample["lines"]:
                if row["status"] != "incomplete":
                    hits[row["line"]] = "auto_exact" if row["status"] == "equal" else "auto_candidate"
    if not any(s["mode"] == "auto" for s in samples):
        notes.append("未提供自动样本；零计入不表示工具无能力。")

    kinds = classify(text)
    for table in tables.values():
        start, end = table["start"], table["end"]
        table["counts"] = count(kinds[start - 1:end], [s for line, s in hits.items() if start <= line <= end])
        del table["fields"]
    files = {}
    groups = defaultdict(list)
    for path in paths:
        rel = path.relative_to(folder).as_posix()
        section = "parts/" if rel.startswith("parts/") else "other"
        if rel in ("character.py", "__init__.py"):
            section = rel
        if path == entry:
            stats = count(kinds, list(hits.values()))
        else:
            stats = count(classify(path.read_text(encoding="utf-8-sig")))
        files[path.relative_to(root).as_posix()] = dict(section=section, **stats)
        groups[section].append(stats)
    return dict(totals=totals(files.values()), files=files, sections={k: totals(v) for k, v in groups.items()},
                bindings=tables, samples=samples, notes=notes)


def cell(value):
    return escape(str(value), quote=False).replace("|", "&#124;").replace("`", "&#96;")


def stats_table(lines, pairs):
    lines.extend(["|范围|物理|代码|纯注释|空白|自动同值|占物理|占代码|自动异值候选|占物理|占代码|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for title, stats in pairs:
        row = [cell(title)] + [str(stats[k]) for k in ("physical", "code", "comment", "blank")]
        for group in ("auto_exact", "auto_candidate"):
            row.append(str(stats[group]))
            for base in ("physical", "code"):
                pct = stats[f"{group}_pct_{base}"]
                row.append("—" if pct is None else f"{pct:.6f}%")
        lines.append("|" + "|".join(row) + "|")
    lines.append("")


def sample_details(lines, sample):
    mode = {"auto": "自动", "assisted": "辅助（不计）", "unmarked": "无自动声明（不计）"}[sample["mode"]]
    lines.extend([f"### {sample['symbol']} · {mode} · {cell(sample['file'])}", ""])
    if sample["lines"]:
        lines.extend(["|源文件:物理行|整行对照|字段：源码值 ← 样本值（报告行）|", "|---|---|---|"])
        labels = {"equal": "全同", "different": "键齐异值", "incomplete": "缺测、形状不符或混有其他语句"}
        for row in sample["lines"]:
            details = []
            for field in row["fields"]:
                other = field["sample"]
                value = "缺测" if other is None else f"{other['value']!r}（{other['lines']}）"
                details.append(cell(f"{field['path']}：{field['source']!r} ← {value}"))
            place = f"{cell(sample['source'])}:{row['line']}"
            lines.append(f"|{place}|{labels[row['status']]}|{'<br>'.join(details)}|")
        lines.append("")
    if not sample["fields"]:
        lines.extend(["空报告，未获得可对照的测量字段。", ""])
    for key in sample["unused"]:
        field = sample["fields"][key]
        lines.append(f"- 未绑定或无同名字段（不计）：{key} = {cell(repr(field['value']))}，报告行 {field['lines']}")
    lines.append("")


def markdown(report):
    lines = ["# 角色专属源码 · 实测覆盖率", ""]
    roles = report["characters"]
    stats_table(lines, [(k, v["totals"]) for k, v in roles.items()] + [("合计", report["totals"])])
    lines.extend("- " + note for note in report["method"])
    for name, data in roles.items():
        lines.extend(["", f"## {cell(name)} · {len(data['files'])} 份源码", ""])
        lines.extend("- " + note for note in data["notes"])
        lines.extend(["", "### 包分区", ""])
        stats_table(lines, data["sections"].items())
        lines.extend(["### 逐文件", ""])
        stats_table(lines, data["files"].items())
        if data["bindings"]:
            lines.extend(["### 入口内的工具目标表（已含于上表，不另加）", ""])
            stats_table(lines, [(f"{k}：{v['start']}–{v['end']}，绑定行 {v['binding']}", v["counts"])
                                for k, v in data["bindings"].items()])
        for sample in data["samples"]:
            sample_details(lines, sample)
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."), help="工程根目录；样本和输出相对它解析")
    parser.add_argument("--sample", action="append", default=[], metavar="角色=文件", help="可重复传入单份 .md 或 .py 报告")
    parser.add_argument("--out", type=Path, required=True, help="根目录 .build 下的报告子目录")
    args = parser.parse_args()
    try:
        root = args.root.resolve(strict=True)
        out = (root / args.out).resolve()
        if root / ".build" not in out.parents:
            raise ValueError("输出仅允许位于工程 .build 的子目录")
        roles = list(packages(root))
        if not roles:
            raise ValueError("根目录没有可识别的角色包")
        samples = samples_by_role(root, roles, args.sample)
        data = {name: analyze(root, name, samples[name]) for name in roles}
        summary = totals([v["totals"] for v in data.values()])
        report = dict(method=METHOD, characters=data, totals=summary, file_count=sum(len(v["files"]) for v in data.values()))
        outputs = {"coverage.json": json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   "coverage.md": markdown(report)}
        if any(p.is_symlink() or (p.exists() and p.stat().st_nlink > 1) for p in (out / file for file in outputs)):
            raise ValueError("输出文件不能是链接")
        if any((root / s["file"]).resolve() == out / "coverage.md"
               for group in samples.values() for s in group):
            raise ValueError("不能覆盖输入报告")
        out.mkdir(parents=True, exist_ok=True)
        for file, content in outputs.items():
            (out / file).write_text(content, encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False))
    except (ValueError, OSError, SyntaxError, RecursionError, tokenize.TokenError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
