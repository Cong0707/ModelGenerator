"""制作源码地图和中文工单；只读源码，不导入任何待审模块。
0：未发现规则命中，1：有待处理项，2：用法或报告写入错误。
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict, deque
from hashlib import sha256
from html import escape
from importlib.util import resolve_name
import json
from pathlib import Path
import re
import stat
import sys
import unicodedata


PYTHON = {".py", ".pyi", ".pyw"}
ASSETS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff", ".exr", ".blend", ".glb", ".npz", ".npy"}
BACKENDS = {"bpy", "_bpy", "bmesh", "mathutils", "bpy_extras", "gpu", "gpu_extras", "bgl", "blf"}
# A declared import surface, not a probe of installed packages.
PACKAGES = {"numpy", "scipy", "PIL", "cv2", "skimage", "shapely", "trimesh", "imageio", "matplotlib",
            "skia", "compression", "manifold3d", "numba"}
KNOWN_ROLES = {"gemini", "claude", "chatgpt", "deepseek", "grok", "qwen", "doubao", "kimi"}
CONTROL = {"main.py", "common", "tools", "data", "docs"}
RETIRED = {"articulation", "package_mesh", "preview", "recipe", "specs", "surfaces",
           "parts.cranial", "parts.figure"}
CHECK_LIBS = {"unittest", "pytest", "doctest", "nose", "nose2"}
CHECK_DIRS = {"tests", "test", ".pytest_cache", "__tests__", "_selftest"}
LEGACY_CONFIG = {"profile.json", "spec.json"}
DEFINITION = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
# Individual names only. No source directories or machine-specific locations are needed.
OLD_NAMES = {"atelier", "ai_cast", "light-equals-one", "opus_lib", "studio"}
OLD_APIS = {"char", "blender"}
OLD_FIELD = re.compile(r"\b(?:legacy_(?:source|entry|module|refs|root)|upstream_(?:root|entry|path)|v\d+_gemini)", re.I)
OLD_MODULE = re.compile(r"\b(?:char|blender)\.(?:lib|modules|build)\b", re.I)
ABS_PATH = re.compile(
    r"(?<![a-z0-9])(?:[a-z]:[/\\]|\\\\[\w.-]+\\[\w$.-]+|/(?:home|users|mnt|opt|tmp|var|workspace|root|usr)/)", re.I,
)
PARENT_PATH = re.compile(r"(?<!\.)\.\.[/\\]")
LEGACY_BRANCH = re.compile(r"control-study/|(?<![a-z0-9_])(?:_offline|measured_control_geometry|study_pose|rest_source|proof_painter)(?![a-z0-9_])", re.I)
HEX_INK = re.compile(r"#([a-f0-9]{3,4}|[a-f0-9]{6}|[a-f0-9]{8})(?![a-f0-9])", re.I)
FEATURE = re.compile(
    r"猫耳|猫尾|猫娘|猫铃|兽耳|狐耳|星饰|星形发|星冠|星芒|发饰|发箍|头花|头饰|指挥棒|蝴蝶结|尾巴|异色瞳|呆毛"
    r"|星光猫|花穗|星夹|猫爪|猫须|异瞳|猫毛|发夹|发带|星坠|星链|猫尾巴"
    r"|(?:cat|fox|animal)[ _-]?(?:ear|tail)|headdress|head[ _-]?flower|hair[ _-]?(?:pin|ornament|bow)"
    r"|(?:outfit|brooch|dress)[ _-]?star|star[ _-]?(?:pin|charm|dress|ornament)|conductor[ _-]?baton", re.I,
)
COLOR = re.compile(
    r"#(?:[0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})(?![\da-f])|\b(?:rgb|hsl)a?\s*\(\s*[.\d]"
    r"|(?:color|colour|rgba?|palette|tint|肤色|发色|瞳色)[\w.]*[\x22\x27 ]*(?::|=)\s*[\x22\x27]?(?:[\[(]\s*[+.-]?\d|red|blue|green|yellow|purple|black|white|pink|gold|0x[0-9a-f]+)", re.I,
)
COLOR_KEY = re.compile(r"(?:colou?r|rgba?|palette|tint|肤色|发色|瞳色)", re.I)
# Distinguish dimensional assignments from dimensionless shape functions and tolerances.
COORD_KEY = re.compile(
    r"(?:eye|iris|chin|nose|jaw|mouth|head|crown|hull|hip|shoulder|waist|bust|torso|neck|knee|shoe|palm|wrist|ankle|leg|body)"
    r"[\w.]*_(?:[xyz]|r[xyz]|half_[wh]|width|height|depth|length|radius|center|axes|pos|origin|xyz|position|mm|m)\b"
    r"|(?:^|\b|_)(?:height_m|stature|body_height|coordinates?|landmarks?|position|origin|xyz)\b"
    r"|(?:眼位|眼高|身高|下巴|嘴位|发冠|髋高|肩宽|瞳距|坐标)", re.I,
)
NUMBER = r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
COORD_VALUE = re.compile(
    r"^[\x22\x27 ]*(?::\s*[A-Za-z_.]+(?:\[[^=;]*\])?)?\s*(?:[:=：]|\bis\b)\s*[\x22\x27 ]*[\[(]?\s*"
    + NUMBER + r"(?=\s*(?:$|[\x22\x27,;#})\]]|mm\b|cm\b|m\b|px\b))"
)
# High-specificity dimensional fingerprints from the baseline; never used for geometry.
FINGERPRINTS = {1.4912, 1.528, 1.5667, 1.594, 1.703, 0.0352, 0.01772, 0.0975, 0.1075, 0.1185, 0.1235, 0.0845, 0.1268}
DIMENSION = re.compile(r"(?<![.\w])" + NUMBER + r"(?![.\w])")

FIX = {
    "root": "根目录只保留 main.py；公共制作逻辑放 common，独立工具放 tools。",
    "test": "移除单测目录、脚本、框架导入或验证包装器，保留实际生产工具。",
    "studio": "删除角色内制作库，改从项目唯一的 common 包导入生产模块。",
    "prototype": "清除旧试模分支、独立原型、旧模板或对应入口，统一走原生装配。",
    "role_json": "角色定义与专属参数常量统一放入本包的 character.py。",
    "table": "在 character.py 定义 ART_ 分区字典常量，按同名小写键显式绑定；表中只放字面量。",
    "owner": "同名核心只保留一个定义；删除影子实现，并从公共模块导入。",
    "copy": "对照列出的源码段，抽取唯一算法到公共层，差异由参数提供。",
    "unowned": "明确脚本归属：公共制作逻辑、独立工具，或含 character.py 的角色包。",
    "read": "还原可读的文本源码，移除外链、别名目录或不可检查文件。",
    "empty": "明确指定含业务源码的项目根目录。",
    "syntax": "按行修复语法或作用域错误；此文件的依赖及重复分析尚不完整。",
    "data": "修复数据格式，再核对解码后的字段。",
    "role": "将角色名、专属模块名移出通用层，参数从调用方传入。",
    "feature": "将专属造型、饰物或服装移入角色包。",
    "color": "改为由角色配置提供色值；通用层仅保留色彩算法。",
    "coordinate": "核对命中坐标与量纲，改用传入尺寸或归一化比例。",
    "old": "清除旧目录、桥接字段及跨库模块；迁入独立实现。",
    "absolute": "使用显式输入或项目内相对资源，不绑定本机目录。",
    "path": "移除搜索路径修改，使用正常包入口与包内导入。",
    "delegate": "移除外部脚本委派或不可核验的代码装载。",
    "tool_local": "单文件自包含；去掉相对导入、兄弟脚本或本地资源依赖。",
    "tool_backend": "工具仅用普通 Python，去掉原生后端依赖。",
    "eager_backend": "移至生产函数或受授权状态保护的分支；检查入口到该模块的整条导入链。",
    "guard": "原生开关须由后端已装载与项目显式授权共同决定，不能在本地伪造。",
    "boundary": "移除通用层到具体角色、角色之间或生产层到工具的反向依赖。",
    "missing": "补齐模块/符号，或校对相对导入层级和声明的第三方依赖。",
    "dynamic": "改为可核验的静态导入或限定在已知角色入口。",
}


def normalized(s):
    return unicodedata.normalize("NFKC", s).casefold()


def module_name(rel):
    parts = Path(rel).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def static_text(node, constants):
    """Fold literal string pieces only; never execute code or resolve target imports."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bytes):
            return node.value.decode("utf-8", "replace")
        if isinstance(node.value, str):
            return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
        a, b = static_text(node.left, constants), static_text(node.right, constants)
        if a is not None and b is not None and len(a) + len(b) < 65536:
            return a + ("/" if isinstance(node.op, ast.Div) else "") + b
    if isinstance(node, ast.JoinedStr):
        pieces = [static_text(x.value if isinstance(x, ast.FormattedValue) else x, constants) for x in node.values]
        if None not in pieces:
            return "".join(pieces)
    return None


def qualified(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return qualified(node.value, aliases) + "." + node.attr
    if isinstance(node, ast.Subscript):
        return qualified(node.value, aliases)
    if isinstance(node, ast.Call) and node.args and qualified(node.func, aliases) in {"__import__", "importlib.import_module"}:
        return static_text(node.args[0], {}) or ""
    if isinstance(node, ast.Call) and qualified(node.func, aliases) == "getattr" and len(node.args) >= 2:
        return qualified(node.args[0], aliases) + "." + (static_text(node.args[1], {}) or "?")
    return ""


def names_bound(tree):
    """Module exports include global stores reached from import-time configuration calls."""
    names = set()
    invoked = set()
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    calls = []
    todo = list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.append(node.func.id)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        if isinstance(node, ast.ImportFrom) and not node.module:
            # An initializer cannot prove its own relative dependency exists.
            names.update(a.asname for a in node.names if a.asname)
            continue
        if isinstance(node, ast.alias):
            names.add(node.asname or node.name.split(".")[0])
        todo.extend(ast.iter_child_nodes(node))
    while calls:
        fn = calls.pop()
        if fn in invoked or fn not in functions:
            continue
        invoked.add(fn)
        scope = functions[fn].body
        declared = {name for stmt in scope if isinstance(stmt, ast.Global) for name in stmt.names}
        for stmt in scope:
            # Tuple and list unpacking expose every target as an individual Store.
            if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                for item in ast.walk(stmt):
                    if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store) and item.id in declared:
                        names.add(item.id)
            if isinstance(stmt, (ast.Expr, ast.Assign, ast.AnnAssign, ast.Return)):
                calls.extend(c.func.id for c in ast.walk(stmt) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name))
    return names


def rejects(statement, *required):
    """An OR of rejection conditions must raise on every required mismatch."""
    if not isinstance(statement, ast.If) or not isinstance(statement.body[0], ast.Raise):
        return False
    test = statement.test
    terms = test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or) else [test]
    return set(required) <= {ast.unparse(term) for term in terms}


def runtime_gate(tree):
    """Require a conjunction, not a similarly named flag or a permissive fallback."""
    if tree is None:
        return False
    values = [n.value for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
              if any(isinstance(t, ast.Name) and t.id == "NATIVE"
                     for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
    if len(values) != 1 or not isinstance(values[0], ast.BoolOp) or not isinstance(values[0].op, ast.And):
        return False
    loaded = authorized = False
    for test in values[0].values:
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            continue
        left, right = test.left, test.comparators[0]
        if isinstance(test.ops[0], ast.In) and static_text(left, {}) == "bpy" and qualified(right, {}) == "sys.modules":
            loaded = True
        if (isinstance(test.ops[0], ast.Eq) and isinstance(left, ast.Call) and left.args
                and qualified(left.func, {}) in {"os.environ.get", "os.getenv"}
                and static_text(left.args[0], {}) == "MODELGEN_NATIVE" and static_text(right, {}) == "1"
                and (len(left.args) == 1 or static_text(left.args[1], {}) in {"", "0"})):
            authorized = True
    return loaded and authorized


INVENTORY = {"source": "实际项目源码与配置", "build": "根构建产物", "dependencies": "构建目录内解包依赖",
             "wheels": "第三方轮子", "cache": "编译缓存", "asset": "静态资源",
             "documents": "说明及非源码数据", "metadata": "版本元数据"}


# Legacy arm corrections are inputs rather than generated character data.
POSE_DATA = {
    "common/data/pose/raise_psd.npz":
        (4000739, "1f6fc3754c2aa41df15b6775eb444f5c24f24c0badc83424dff5ed2fa84c7860"),
    "common/data/pose/raise_psd_rest.npz":
        (294915, "92d81a9ff890ab7036a88be6a09f1a76481f57e637604c400ad7f710dab34a8d"),
}


def check_path(rel, is_dir, issue):
    path, parts = rel.as_posix(), tuple(map(normalized, rel.parts))
    leaf = parts[-1]
    if is_dir:
        if (len(parts) == 1 and leaf == "data") or leaf == "references":
            issue("read", path, 0, "已删除的根数据或角色图包目录不应重现")
        if leaf in CHECK_DIRS:
            issue("test", path, 0)
        if leaf == "studio":
            issue("studio", path, 0)
        if len(parts) == 2 and parts[0] not in CONTROL and leaf == "parameters":
            issue("table", path, 0, "角色参数应内联，不应保留独立数据包")
        if leaf == "_template":
            issue("prototype", path, 0)
        return
    if leaf in LEGACY_CONFIG or (rel.suffix.lower() == ".json" and len(parts) > 1 and parts[0] not in CONTROL):
        issue("role_json", path, 0)
    suffix = rel.suffix.lower()
    if len(parts) == 1 and path != "main.py" and suffix in PYTHON | {".ps1", ".sh", ".bat", ".cmd", ".vbs", ".js"}:
        issue("root", path, 0)
    if suffix not in PYTHON:
        return
    stem = normalized(rel.stem)
    if stem in {"test", "conftest", "tests"} or stem.startswith("test_") or stem.endswith("_test"):
        issue("test", path, 0)
    if stem == "studio":
        issue("studio", path, 0)
    if parts[0] == "common" and normalized(module_name(rel)).removeprefix("common.") in RETIRED:
        issue("prototype", path, 0)


def inventory(root, issue):
    """Never follow redirects or open dependencies. Authenticate the two fixed pose inputs as bytes."""
    files = []
    verified = set()
    groups = {key: {"files": 0, "bytes": 0, "types": Counter()} for key in INVENTORY}

    def walk(folder):
        try:
            entries = sorted(folder.iterdir())
        except OSError:
            issue("read", folder.relative_to(root).as_posix(), 0)
            return
        for path in entries:
            rel = path.relative_to(root)
            name = rel.as_posix()
            try:
                info = path.lstat()
            except OSError:
                issue("read", name, 0)
                continue
            inside = rel.parts[0] not in {".build", ".git"}
            directory = stat.S_ISDIR(info.st_mode)
            if inside:
                check_path(rel, directory, issue)
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                issue("read", name, 0, "路径重定向，未跟随")
                continue
            if directory:
                walk(path)
                continue
            if not stat.S_ISREG(info.st_mode):
                issue("read", name, 0)
                continue
            ext = path.suffix.lower()
            if name in POSE_DATA:
                size, digest = POSE_DATA[name]
                try:
                    if info.st_size == size and sha256(path.read_bytes()).hexdigest() == digest:
                        verified.add(name)
                    else:
                        issue("read", name, 0, "抬臂校正数据内容或大小已变更")
                except OSError:
                    issue("read", name, 0, "未能校验抬臂校正数据")
            elif rel.parts[:2] == ("common", "data"):
                issue("read", name, 0, "出现未登记的公共数据文件")
            if rel.parts[0] == ".git":
                key = "metadata"
            elif ext == ".whl":
                key = "wheels"
            elif rel.parts[0] == ".build":
                key = "dependencies" if any(x in {"deps", "site-packages"} for x in rel.parts[1:-1]) else "build"
            elif ext in {".pyc", ".pyo", ".nbi", ".nbc"} or (rel.parts[0] == ".ruff_cache" and ext not in PYTHON):
                key = "cache"
            elif ext in ASSETS:
                key = "asset"
                if rel.parts[0] == "common" and name not in verified:
                    issue("read", name, 0, "公共源码目录中含未认证的二进制资源")
            elif (ext in PYTHON or (ext == ".json" and rel.parts[0] != "docs")
                  or (not ext and info.st_mode & 0o111)):
                key = "source"
                files.append(name)
            else:
                key = "documents"
            groups[key]["files"] += 1
            groups[key]["bytes"] += info.st_size
            groups[key]["types"][ext or "(无后缀)"] += 1

    walk(root)
    for name in sorted(POSE_DATA.keys() - verified):
        issue("missing", name, 0, "缺少经核准的抬臂校正数据")
    return files, groups, sorted(verified)


def grayscale(text):
    """Neutral masks are separate evidence, not proof of a character palette."""
    values = HEX_INK.findall(text)
    if values:
        for code in values:
            step = 2 if len(code) >= 6 else 1
            if len({code[i*step:(i+1)*step] for i in range(3)}) != 1:
                return False
        return COLOR.search(HEX_INK.sub("", text)) is None
    first = re.search(r"(?:colou?r|rgba?|tint)[^=:(]*[:=] *[(\[] *" + ", *".join(["(" + NUMBER + ")"] * 3), text)
    return first is not None and len(set(map(float, first.groups()))) == 1


def numbers(node):
    """Read literal coordinate / colour tuples only, not arithmetic or user code."""
    if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) in {2, 3, 4}:
        result = []
        for value in node.elts:
            sign = 1
            if isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.USub, ast.UAdd)):
                sign = -1 if isinstance(value.op, ast.USub) else 1
                value = value.operand
            if not isinstance(value, ast.Constant) or type(value.value) not in {int, float}:
                return None
            result.append(sign * value.value)
        return tuple(result)
    return None


def declaration(fn):
    """An annotation stub has no implementation; a decorated real body is still audited."""
    return (isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and len(fn.body) == 1
            and isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant)
            and fn.body[0].value.value is Ellipsis)


def expression_only(body):
    """Separate straight bindings and expressions from copied production procedures.
    The appendix still shows each pair, including short mathematical operations.
    """
    statements = [s for s in body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    if not statements:
        return True
    if any(isinstance(n, (ast.comprehension, ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await))
           for stmt in statements for n in ast.walk(stmt)):
        return False
    assignment = (ast.Assign, ast.AnnAssign)
    if all(isinstance(s, assignment) and isinstance(s.value, (ast.Name, ast.Constant)) for s in statements):
        return True  # Direct field wiring, not a calculation.
    if len(statements) == 1:
        stmt = statements[0]
        if isinstance(stmt, (ast.Return, *assignment)):
            return True
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            return not any(isinstance(n, (ast.BinOp, ast.Compare, ast.BoolOp, ast.IfExp)) for n in ast.walk(stmt))
    if len(statements) == 2 and isinstance(statements[-1], ast.Return):
        head = statements[0]
        if isinstance(head, assignment):
            targets = head.targets if isinstance(head, ast.Assign) else [head.target]
            return all(isinstance(t, ast.Name) for t in targets)
    return all(isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name)
               and isinstance(s.value, ast.Constant) for s in statements)


def code_shape(body, params=()):
    """Two signatures: alpha-renamed code and the same structure with variable literal values.

    Do not equate different external operators (e.g. sin and cos). Ignore annotations,
    docstrings and source layout. Use local binding order, not original identifier spellings.
    """
    names = dict.fromkeys(params)
    nodes = [n for stmt in body for n in ast.walk(stmt)]
    for n in nodes:
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names[n.id] = None
        elif isinstance(n, ast.arg):
            names[n.arg] = None
        elif isinstance(n, DEFINITION):
            names[n.name] = None
    names = {key: i for i, key in enumerate(names)}
    precise, skeleton = sha256(), sha256()

    def encode(node):
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            node = ast.Assign(targets=[node.target], value=node.value)
        if isinstance(node, ast.AST):
            encode(type(node).__name__)
            for field, val in ast.iter_fields(node):
                if field in {"annotation", "type_comment", "returns"}:
                    continue
                if field in {"id", "name", "arg"} and val in names:
                    val = names[val]
                if isinstance(node, ast.Constant) and field == "value":
                    precise.update(repr(val).encode("utf-8", "backslashreplace") + b";")
                    skeleton.update(type(val).__name__.encode() + b";")
                else:
                    encode(val)
            encode(")")
        elif isinstance(node, list):
            encode("[")
            for item in node:
                if not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str)):
                    encode(item)
            encode("]")
        else:
            token = repr(node).encode("utf-8", "backslashreplace") + b";"
            precise.update(token)
            skeleton.update(token)

    encode(body)
    operations = sum(isinstance(n, (ast.BinOp, ast.AugAssign, ast.Compare, ast.For, ast.While,
                                    ast.comprehension, ast.BoolOp, ast.IfExp, ast.If, ast.Try)) for n in nodes)
    calls = sum(isinstance(n, ast.Call) for n in nodes)
    return precise.hexdigest(), skeleton.hexdigest(), operations, calls


class Audit:
    def __init__(self, root):
        self.findings = {}
        self.nodes = {}
        self.edges = []
        self.trees = {}
        self.symbols = {}
        self.modules = set()
        self.files, self.groups, self.pose_inputs = inventory(root, self.issue)
        scripts = [f for f in self.files if Path(f).suffix.lower() in PYTHON]
        self.characters = {f.split("/")[0] for f in scripts if "/" in f and f.split("/")[0] not in CONTROL}
        self.tables = {}
        self.overlaps = []
        self.observations = defaultdict(set)
        self.bindings = defaultdict(list)
        for path in ("main.py", "common/__init__.py", "common/production.py", "common/native_entry.py",
                     "common/runtime.py", "common/design.py", "common/registry.py", "example/character.py"):
            if path not in scripts:
                self.issue("missing", path, 0, "生产架构入口缺失")
        for char in sorted(self.characters):
            if not char.isidentifier() or char.startswith("_") or char + "/character.py" not in scripts:
                self.issue("unowned", char, 0)
            if char + "/__init__.py" not in scripts:
                self.issue("missing", char + "/__init__.py", 0, "缺少角色包初始化文件")
        for rel in scripts:
            if rel.split("/")[0] in {"docs", "data"}:
                self.issue("unowned", rel, 0)
        self.character_ids = {normalized(name) for name in self.characters}
        self.part_names = {normalized(Path(f).stem) for f in scripts
                           if f.split("/")[0] in self.characters and "/parts/" in f and "_" in Path(f).stem
                           and not Path(f).stem.startswith("_")}
        roles = KNOWN_ROLES | self.character_ids | {"example"}
        self.roles = re.compile("|".join(re.escape(n) if n in KNOWN_ROLES or not n.isascii() else
                                         r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])" for n in sorted(roles)))
        marker = "(?:" + "|".join(map(re.escape, sorted(OLD_NAMES))) + ")"
        self.old_path = re.compile(r"(?:[/\\.]" + marker + r"\b|\b" + marker + r"[/\\.])")
        self.tool_files = {Path(f).name for f in self.files if f.startswith("tools/")}
        for rel in self.files:
            self.read(root / rel, rel)
        paths = self.trees.get("common/paths.py")
        self.anchored = bool(paths and [ast.unparse(n.value) for n in paths.body if isinstance(n, ast.Assign)
                                        and any(qualified(t, {}) == "PROJECT" for t in n.targets)]
                             == ["Path(__file__).resolve().parent.parent"])
        self.native = runtime_gate(self.trees.get("common/runtime.py"))
        if not self.native:
            self.issue("guard", "common/runtime.py", 0)
        self.index_design()
        for rel, tree in self.trees.items():
            Source(self, rel).visit(tree)
        self.review_core()
        self.reachability()
        self.assembly = self.assembly_map()
        if not self.trees:
            self.issue("empty", ".", 0)

    def issue(self, rule, file, line, detail="", confidence="确证"):
        if detail:
            self.findings.pop((file, line, rule, ""), None)
        key = (file, line, rule, detail)
        self.findings[key] = dict(file=file, line=line, rule=rule, detail=detail, confidence=confidence, fix=FIX[rule])

    def observe(self, rel, line, detail):
        self.observations[rel, detail].add(line)

    def text(self, rel, line, text):
        s = normalized(text)
        root = rel.split("/")[0]
        common = root in {"common", "main.py"}
        if root != "tools" and (LEGACY_BRANCH.search(s) or any(key in s for key in LEGACY_CONFIG)):
            self.issue("role_json" if any(key in s for key in LEGACY_CONFIG) else "prototype", rel, line)
        if (OLD_FIELD.search(s) or OLD_MODULE.search(s) or self.old_path.search(s)
                or (common and any(name in s for name in OLD_NAMES))):
            self.issue("old", rel, line)
        if ABS_PATH.search(s) or (PARENT_PATH.search(s) and (common or Path(rel).suffix.lower() in PYTHON)):
            self.issue("absolute", rel, line)
        if root in self.characters:
            for match in self.roles.finditer(s):
                if match.group() != normalized(root) and match.group() in self.character_ids:
                    self.issue("boundary", rel, line, match.group())
        if not common:
            return
        # Template selection is a CLI input; prose such as “for example” is not an identity.
        for m in self.roles.finditer(s.replace("for example", "")):
            if m.group() != "example" or root == "common":
                self.issue("role", rel, line, m.group())
        if FEATURE.search(s) or any(name in s for name in self.part_names):
            self.issue("feature", rel, line, confidence="规则推断")
        if COLOR.search(s) or any(COORD_VALUE.match(s[m.end():]) for m in COLOR_KEY.finditer(s)):
            if grayscale(s):
                self.observe(rel, line, "中性灰度、遮罩或默认色，核对是否承载角色色义")
            else:
                self.issue("color", rel, line, confidence="规则推断")
        for m in COORD_KEY.finditer(s):
            rhs = COORD_VALUE.match(s[m.end():])
            if rhs:
                number = re.search(NUMBER + r"$", rhs.group())
                if number and float(number.group()) == 0:
                    self.observe(rel, line, "零坐标原点或默认偏移")
                else:
                    self.issue("coordinate", rel, line, m.group(), "规则推断")
        for match in DIMENSION.finditer(s):
            value = abs(float(match.group()))
            if value in FINGERPRINTS:
                if value >= 1 or COORD_KEY.search(s) or re.search(r"= *$", s[:match.start()]):
                    self.issue("coordinate", rel, line, "量体数值候选 " + match.group(), "规则推断")
                else:
                    self.observe(rel, line, "局部阈值与量体数字相同，核对量纲：" + match.group())

    def read(self, path, rel):
        suffix = path.suffix.lower()
        self.text(rel, 0, rel)
        node = self.nodes[rel] = {"file": rel, "lines": 0, "module": None, "parsed": False if suffix in PYTHON else None}
        try:
            raw = path.read_bytes()
            text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
            if "\x00" in text:
                raise ValueError("NUL")
        except (OSError, ValueError):
            self.issue("read", rel, 0)
            return
        lines = text.splitlines()
        node["lines"] = len(lines)
        for number, line in enumerate(lines, 1):
            self.text(rel, number, line)
        if suffix == ".json":
            try:
                data = json.loads(text)
                for i, line in enumerate(lines, 1):
                    for match in re.finditer(r'"(?:\\.|[^"\\])*"', line):
                        self.text(rel, i, json.loads(match.group()))
                # Preserve line coordinates above; separately catch multi-line numeric fields.
                if rel.startswith("common/"):
                    self.numeric_data(rel, data)
            except (ValueError, RecursionError) as error:
                self.issue("data", rel, getattr(error, "lineno", 0))
        if suffix not in PYTHON and not (text.startswith("#!") and "python" in lines[0].lower()):
            return
        if "/" not in rel and rel != "main.py":
            self.issue("root", rel, 0)
        module = module_name(rel)
        node.update(module=module, parsed=False)
        try:
            tree = ast.parse(text, filename=rel)
            compile(tree, rel, "exec", dont_inherit=True)
        except (SyntaxError, ValueError, RecursionError) as error:
            self.issue("syntax", rel, getattr(error, "lineno", 0) or 0, type(error).__name__)
            return
        node["parsed"] = True
        self.trees[rel] = tree
        if suffix != ".pyi":
            if module in self.symbols:
                self.issue("owner", rel, 0, "导入目标重名：" + module)
            self.symbols[module] = names_bound(tree)
            bits = module.split(".")
            self.modules.update(".".join(bits[:i]) for i in range(1, len(bits) + 1))

    def numeric_data(self, rel, value):
        if isinstance(value, dict):
            for key, item in value.items():
                numeric = type(item) in (float, int) or (isinstance(item, list) and any(type(x) in (int, float) for x in item))
                if numeric and (COORD_KEY.search(key) or COLOR_KEY.search(key)):
                    rule = "color" if COLOR_KEY.search(key) else "coordinate"
                    if not any(f == rel and r == rule for f, _, r, _ in self.findings):
                        self.issue(rule, rel, 0, confidence="规则推断")
                self.numeric_data(rel, item)
        if isinstance(value, list):
            for item in value:
                self.numeric_data(rel, item)

    def index_design(self):
        """Trace literal art tables to their entry bindings without importing a character."""
        for char in sorted(self.characters):
            entry = char + "/character.py"
            tables = self.tables[char] = []
            tree = self.trees.get(entry)
            if tree is None:
                continue  # Missing and unreadable entries are reported by the inventory.
            constants = {}
            for stmt in tree.body:
                if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    continue
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                names = [n.id for target in targets for n in ast.walk(target)
                         if isinstance(n, ast.Name) and n.id.startswith("ART_")]
                if not names:
                    continue
                if len(targets) != 1 or not isinstance(targets[0], ast.Name) or isinstance(stmt, ast.AugAssign):
                    self.issue("table", entry, stmt.lineno, "每张参数表须单独声明，不得在原表上追加修改")
                    continue
                name = names[0]
                if name in constants:
                    self.issue("table", entry, stmt.lineno, "重复声明：" + name)
                constants[name] = stmt.lineno
                if not isinstance(stmt.value, ast.Dict):
                    self.issue("table", entry, stmt.lineno, name + " 必须是本文件内的字典字面量")
                    continue
                for node in ast.walk(stmt.value):
                    if not isinstance(node, (ast.Dict, ast.List, ast.Tuple, ast.Constant, ast.UnaryOp,
                                             ast.UAdd, ast.USub, ast.Load)):
                        self.issue("table", entry, getattr(node, "lineno", stmt.lineno),
                                   name + " 含非字面量：" + type(node).__name__)
                    if isinstance(node, ast.Dict) and None in node.keys:
                        self.issue("table", entry, node.lineno, name + " 含字典展开，无法确认来源")
                    row = numbers(node)
                    if row and sum(v not in (-1, 0, 1) for v in row) >= 2:
                        self.bindings[row].append(f"{entry}:{node.lineno} ({name})")

            fn = next((s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == "parameters"), None)
            if fn is None:
                continue  # assembly_map reports missing callbacks.
            body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
            if (fn.decorator_list or fn.args.args or fn.args.posonlyargs or fn.args.kwonlyargs
                    or fn.args.vararg or fn.args.kwarg or len(body) != 1 or not isinstance(body[0], ast.Return)
                    or not isinstance(body[0].value, ast.Dict) or not body[0].value.keys):
                self.issue("table", entry, fn.lineno, "parameters() 应直接返回非空的显式参数映射")
                continue
            mapping = body[0].value
            seen = set()
            for key, value in zip(mapping.keys, mapping.values):
                section = key.value if isinstance(key, ast.Constant) else None
                if not isinstance(section, str) or not section.isidentifier() or section != section.lower():
                    self.issue("table", entry, value.lineno, "分区键必须是小写标识符字符串")
                    continue
                symbol = "ART_" + section.upper()
                if symbol in seen:
                    self.issue("table", entry, key.lineno, "重复绑定：" + section)
                seen.add(symbol)
                line = constants.get(symbol)
                if not line or not isinstance(value, ast.Name) or value.id != symbol:
                    self.issue("table", entry, key.lineno, f"分区 {section} 必须绑定本文件的 {symbol}")
                tables.append(dict(file=entry, section=section, symbol=symbol, line=line, binding=key.lineno))
            for name in sorted(constants.keys() - seen):
                self.issue("table", entry, constants[name], "未绑定的参数表：" + name)

    def review_core(self):
        """Cross-package ownership and clone evidence. Compare bodies even inside one file."""
        owners, exact, shapes = defaultdict(list), defaultdict(list), defaultdict(list)
        for rel, tree in self.trees.items():
            path = Path(rel)
            if path.stem not in {"__init__", "character"}:
                owners[normalized(path.stem)].append(rel)
            for n in ast.walk(tree):
                if isinstance(n, (ast.Module, *DEFINITION, ast.If, ast.With, ast.Try)):
                    defined = {}
                    for stmt in n.body:
                        if declaration(stmt):
                            self.observe(rel, stmt.lineno, "类型签名声明，无实现体（省略号）")
                        elif isinstance(stmt, DEFINITION):
                            if stmt.name in defined:
                                self.issue("owner", rel, stmt.lineno, f"{stmt.name} 另见 {rel}:{defined[stmt.name]}")
                            defined[stmt.name] = stmt.lineno
                if declaration(n):
                    continue
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [x.arg for x in ast.iter_child_nodes(n.args) if isinstance(x, ast.arg)]
                    blocks = [(n.name, n.lineno, n.body, args)]
                elif isinstance(n, ast.If) and n.orelse:
                    blocks = [(label, arm[0].lineno, arm, ()) for label, arm in (("if", n.body), ("else", n.orelse))]
                else:
                    continue
                for label, line, body, args in blocks:
                    value, shape, ops, calls = code_shape(body, args)
                    loc = dict(file=rel, line=line, end=body[-1].end_lineno, name=label,
                               operations=ops, calls=calls, digest=value, expression_only=expression_only(body))
                    scope = (rel, n.lineno) if isinstance(n, ast.If) else None
                    exact[scope, value].append(loc)
                    shapes[scope, shape].append(loc)
        for name, paths in owners.items():
            if len(paths) > 1 and any(p.startswith("common/") for p in paths):
                for rel in paths:
                    self.issue("owner", rel, 0, name + " 同名模块：" + "、".join(p for p in paths if p != rel))
        for mode, groups in (("同构", exact), ("常量差异", shapes)):
            for items in groups.values():
                if len(items) < 2 or (mode == "常量差异" and len({x["digest"] for x in items}) == 1):
                    continue
                algorithm = any(not x["expression_only"] for x in items)
                self.overlaps.append(dict(mode=mode, algorithm=algorithm, locations=items))
                if algorithm:
                    for i, item in enumerate(items):
                        other = items[1] if i == 0 else items[0]
                        detail = f"{item['name']} ↔ {other['file']}:{other['line']} {other['name']} ({mode})"
                        self.issue("copy", item["file"], item["line"], detail, "结构相似，须目审")

    def reachability(self):
        """Each dotted import also runs its package initializers. Prefer any eager path."""
        graph = defaultdict(list)
        entries = set()
        for rel, node in self.nodes.items():
            if node["parsed"] and ("/" not in rel or rel.startswith("tools/") or rel == "common/__init__.py"):
                entries.add(node["module"])
        for char in self.characters:
            entries.update((char, char + ".character"))
        for e in self.edges:
            if e["kind"] == "local":
                bits = e["target"].split(".")
                for depth in range(1, len(bits) + 1):
                    target = ".".join(bits[:depth])
                    if target in self.symbols:
                        graph[self.nodes[e["file"]]["module"]].append((target, e["deferred"]))

        def routes(allow_lazy, roots):
            paths = {name: [name] for name in sorted(roots)}
            queue = deque(paths)
            while queue:
                name = queue.popleft()
                for target, delayed in graph[name]:
                    if target not in paths and (allow_lazy or not delayed):
                        paths[target] = paths[name] + [target]
                        queue.append(target)
            return paths

        eager, all_paths = routes(False, entries), routes(True, entries)
        production_paths = routes(True, {"main"})
        for module in ("common.registry", "common.design", "common.native_entry", "common.production"):
            if module not in production_paths:
                self.issue("missing", module.replace(".", "/") + ".py", 0, "未能从源码入口追溯生产路径")
        selected = {e["target"] for e in self.edges if e["dispatch"]}
        for char in sorted(self.characters):
            for module in (char, char + ".character"):
                if module not in selected:
                    self.issue("dynamic", char + "/character.py", 0, "未找到受约束的包/入口分派：" + module)
        for node in self.nodes.values():
            module = node["module"]
            if module:
                node["load"] = "eager" if module in eager else "deferred" if module in all_paths else "unlinked"
                node["route"] = eager.get(module, all_paths.get(module, []))
        for e in self.edges:
            if e["kind"] != "backend" or e["file"].startswith("tools/"):
                continue
            node = self.nodes[e["file"]]
            if not e["deferred"] and node["load"] != "deferred":
                e["rules"].append("eager_backend")
                self.issue("eager_backend", e["file"], e["line"], " → ".join([*node["route"], e["target"]]))

    def assembly_map(self):
        """Locate the unique binding and production hand-off; do not infer a runtime trace."""
        sequence = []
        for rel, name, targets in (
            ("common/native_entry.py", "main", ("registry.load", "recipe.parameters", "design.bind", "production.assemble")),
            ("common/production.py", "assemble", ("recipe.model", "recipe.present", "host.finalize")),
        ):
            module = self.trees.get(rel)
            if not module:
                continue
            fn = next((s for s in module.body if isinstance(s, ast.FunctionDef) and s.name == name), None)
            if fn is None:
                self.issue("missing", rel, 0, "装配入口：" + name)
                continue
            calls = sorted((s for s in ast.walk(fn) if isinstance(s, ast.Call) and qualified(s.func, {}) in targets),
                           key=lambda s: (s.lineno, s.col_offset))
            steps = [qualified(s.func, {}) for s in calls]
            if tuple(steps) != targets:
                self.issue("boundary", rel, fn.lineno, "核对唯一调度顺序：" + " → ".join(targets), "需核对入口")
            sequence.extend(dict(file=rel, line=call.lineno, target=target) for call, target in zip(calls, steps))
        for char in sorted(self.characters):
            rel = char + "/character.py"
            module = self.trees.get(rel)
            if not module:
                continue
            defined = {s.name for s in module.body if isinstance(s, ast.FunctionDef) and not declaration(s)}
            for name in ("design", "parameters", "model", "present"):
                if name not in defined:
                    self.issue("missing", rel, 0, "角色回调：" + name)
        return sequence


    def report(self):
        rows = [self.findings[key] for key in sorted(self.findings)]
        counts = Counter(x["rule"] for x in rows)
        summary = {"status": "fail" if rows else "ok", "findings": len(rows),
                   "review_groups": len(self.observations) + sum(not g["algorithm"] for g in self.overlaps),
                   "files": len(self.files), "python": sum(n["parsed"] is not None for n in self.nodes.values()),
                   "parsed": len(self.trees), "edges": len(self.edges), "by_rule": counts,
                   "load": Counter(n["load"] for n in self.nodes.values() if "load" in n),
                   "backend_edges": sum(e["kind"] == "backend" for e in self.edges),
                   "dispatch_edges": sum(e["dispatch"] and e["target"].endswith(".character") for e in self.edges),
                   "package_edges": sum(e["dispatch"] and not e["target"].endswith(".character") for e in self.edges)}
        roles = sorted(self.characters)
        return {"summary": summary, "inventory": self.groups, "characters": roles,
                "pose_inputs": [{"path": p, "bytes": POSE_DATA[p][0], "sha256": POSE_DATA[p][1],
                                 "verified": p in self.pose_inputs} for p in POSE_DATA],
                "assembly": self.assembly, "parameter_bindings": self.tables, "overlaps": self.overlaps,
                "observations": [dict(file=f, detail=msg, lines=sorted(lines))
                                 for (f, msg), lines in sorted(self.observations.items())],
                "native_guard_verified": self.native,
                "nodes": list(self.nodes.values()), "edges": self.edges, "findings": rows,
                "limits": ["查源不加载项目或依赖，不执行装配，不能据此判断造型、变形、视觉质量或实际运行路径。",
                           "只分析项目内源码；根 .build 下全部是产物或依赖。二进制不参与源码判读；另核查抬臂输入的具体路径、长度和 SHA-256。",
                           "位置为项目相对文件及 1 起算行号；0 为路径级、缺失文件或未知位置。",
                           "量体和配色提示来自字段、字面量及参数表向量；中性数学常量可能重合，须对照上下文。",
                           "AST 比对忽略局部命名、注解与文档字符串；区分仅常量不同的候选，不能识别所有语义等价改写。",
                           "图中导入、角色分派与延迟边按源码静态展开，不代表某次运行必然执行。"]}


class Source(ast.NodeVisitor):
    """Record edges from syntax, including imports inside nested functions and handlers."""

    def __init__(self, audit, rel):
        self.audit, self.rel = audit, rel
        self.root = rel.split("/")[0]
        self.tool = self.root == "tools"
        self.char = self.root in audit.characters
        self.package = ".".join(Path(rel).parts[:-1])
        self.aliases = {}
        self.constants = {}
        self.local_paths = {"__file__": Path(rel)}
        self.deferred = False
        self.guard = False
        self.function = None
        self.scope = None
        self.calls = defaultdict(set)
        self.in_functions = []

    def visit_Module(self, node):
        self.defined = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
        self.generic_visit(node)
        # A function called at import time is not a lazy boundary. Include wrapper chains.
        active = set()
        todo = list(self.calls[None])
        while todo:
            fn = todo.pop()
            if fn not in active:
                active.add(fn)
                todo.extend(self.calls[fn])
        for fn, edge in self.in_functions:
            if fn in active:
                edge["deferred"] = False

    def issue(self, rule, node, detail="", confidence="确证"):
        self.audit.issue(rule, self.rel, node.lineno, detail, confidence)

    def edge(self, node, name, symbol=None, dynamic=False, dispatch=False):
        if dynamic and any(not part.isidentifier() for part in name.split(".")):
            self.issue("dynamic", node, confidence="无法核验")
            return
        target = name
        head = name.partition(".")[0]
        local = head in self.audit.modules or head in {"common", "tools", "main"} or head in self.audit.characters
        backend = head in BACKENDS
        rules = []
        if head in CHECK_LIBS or head in CHECK_DIRS:
            rules.append("test")
        if "studio" in normalized(name).split(".") or normalized(symbol or "") == "studio":
            rules.append("studio")
        if name.startswith("common.") and name[7:] in RETIRED or name == "common" and symbol in RETIRED:
            rules.append("prototype")
        if head in OLD_APIS | OLD_NAMES:
            rules.append("old")
        if backend:
            if self.tool:
                rules.append("tool_backend")
        if self.tool and (local or head + ".py" in self.audit.tool_files or name.startswith(".")):
            rules.append("tool_local")
        if self.root in {"common", "main.py"} or self.char:
            if head in {"main", "tools", "tests"} or (not dispatch and head in self.audit.characters and head != self.root):
                rules.append("boundary")
        if local:
            exports = self.audit.symbols.get(name, set())
            if symbol and symbol != "*" and (name + "." + symbol in self.audit.modules or
                                              symbol not in exports):
                target = name + "." + symbol
            if name not in self.audit.modules or target not in self.audit.modules:
                rules.append("missing")
            kind = "local"
        elif backend:
            kind = "backend"
        elif head in sys.stdlib_module_names:
            kind = "stdlib"
        elif head in PACKAGES:
            kind = "package"
        else:
            kind = "unresolved"
            rules.append("missing")
        for rule in rules:
            self.issue(rule, node, target, "无法核验" if rule == "missing" else "确证")
        self.audit.edges.append(dict(file=self.rel, line=node.lineno, target=target, symbol=symbol,
                                     kind=kind, deferred=self.deferred, dynamic=dynamic, dispatch=dispatch, rules=rules))
        if self.function and not self.guard:
            self.in_functions.append((self.function, self.audit.edges[-1]))

    def visit_Import(self, node):
        for alias in node.names:
            head = alias.name.partition(".")[0]
            self.aliases[alias.asname or head] = alias.name if alias.asname else head
            self.edge(node, alias.name)

    def visit_ImportFrom(self, node):
        name = "." * node.level + (node.module or "")
        if node.level:
            try:
                name = resolve_name(name, self.package)
            except ImportError:
                self.issue("missing", node, name, "无法核验")
        for alias in node.names:
            self.aliases[alias.asname or alias.name] = name + "." + alias.name
            if name == "common.paths" and alias.name == "PROJECT" and self.audit.anchored:
                self.local_paths[alias.asname or alias.name] = Path(".")
            self.edge(node, name, alias.name)

    def visit_FunctionDef(self, node):
        if node.name.startswith("test_"):
            self.issue("test", node, node.name)
        # Decorators and defaults are eager. Only the body is deferred.
        for expr in (*node.decorator_list, node.args, node.returns):
            if expr is not None:
                self.visit(expr)
        old = self.deferred, self.aliases, self.constants, self.local_paths, self.function
        self.deferred = True
        self.function = node.name
        parent, self.scope = self.scope, node
        self.aliases, self.constants, self.local_paths = self.aliases.copy(), self.constants.copy(), self.local_paths.copy()
        for stmt in node.body:
            self.visit(stmt)
        self.scope = parent
        self.deferred, self.aliases, self.constants, self.local_paths, self.function = old

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_If(self, node):
        if qualified(node.test, {}) == "dry_run" and any(not isinstance(s, ast.Return) for s in node.body):
            self.audit.observe(self.rel, node.lineno, "规划分支：确认未构造其他试模")
        self.visit(node.test)
        old = self.deferred, self.guard
        condition = qualified(node.test, self.aliases)
        main_only = (isinstance(node.test, ast.Compare) and len(node.test.ops) == 1
                     and isinstance(node.test.ops[0], ast.Eq) and qualified(node.test.left, {}) == "__name__"
                     and static_text(node.test.comparators[0], {}) == "__main__")
        if condition == "typing.TYPE_CHECKING" or main_only:
            self.deferred = self.guard = True
        elif condition == "common.runtime.NATIVE" or (self.rel == "common/runtime.py" and condition == "NATIVE"):
            if self.audit.native:
                self.deferred = self.guard = True
            else:
                self.issue("guard", node)
        for stmt in node.body:
            self.visit(stmt)
        self.deferred, self.guard = old
        for stmt in node.orelse:
            self.visit(stmt)

    def local_path(self, expr):
        """Resolve explicit script references lexically. Do not stat any paths from source."""
        if isinstance(expr, ast.Name):
            return self.local_paths.get(expr.id)
        if isinstance(expr, ast.Call):
            call = qualified(expr.func, self.aliases)
            if call in {"str", "pathlib.Path"} and len(expr.args) == 1:
                return self.local_path(expr.args[0])
            if isinstance(expr.func, ast.Attribute) and expr.func.attr in {"resolve", "as_posix"}:
                return self.local_path(expr.func.value)
        if isinstance(expr, ast.Attribute) and expr.attr == "parent":
            path = self.local_path(expr.value)
            if path and path.parts:
                return path.parent
        if (isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Attribute)
                and expr.value.attr == "parents" and isinstance(expr.slice, ast.Constant)):
            path = self.local_path(expr.value.value)
            k = expr.slice.value
            if path and type(k) is int and 0 <= k < len(path.parents):
                return path.parents[k]
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
            path, item = self.local_path(expr.left), static_text(expr.right, self.constants)
            if path and item and not Path(item).anchor and ".." not in Path(item).parts:
                return path / item
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str) and expr.value in self.audit.trees:
            return Path(expr.value)
        return None

    def visit_Assign(self, node):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            name = qualified(target, self.aliases)
            if name == "sys.path" or name == "os.environ" and static_text(getattr(target, "slice", None), {}) == "PYTHONPATH":
                self.issue("path", node)
            if isinstance(target, ast.Name):
                value = static_text(node.value, self.constants)
                alias = qualified(node.value, self.aliases)
                path = self.local_path(node.value)
                self.local_paths.pop(target.id, None)
                if path:
                    self.local_paths[target.id] = path
                self.constants.pop(target.id, None)
                self.aliases.pop(target.id, None)
                if value is not None:
                    self.constants[target.id] = value
                if alias:
                    self.aliases[target.id] = alias
        self.generic_visit(node)

    visit_AnnAssign = visit_Assign
    visit_AugAssign = visit_Assign

    def visit_Name(self, node):
        if self.tool and node.id == "__file__":
            self.issue("tool_local", node, "__file__", "规则推断")

    def visit_Constant(self, node):
        s = static_text(node, self.constants)
        if s:
            for offset, line in enumerate(s.splitlines()):
                self.audit.text(self.rel, min(node.lineno + offset, node.end_lineno), line)
            if self.tool and s.endswith((".py", ".pyw")) and Path(s).name in self.audit.tool_files:
                self.issue("tool_local", node, Path(s).name)

    def visit_Tuple(self, node):
        if self.root in {"common", "main.py"}:
            vector = numbers(node)
            sources = self.audit.bindings.get(vector)
            if sources:
                detail = f"{vector} 同参数表 {sources[0]}"
                if len(vector) > 2:
                    self.issue("coordinate", node, detail, "数值重合，须目审")
                else:
                    self.audit.observe(self.rel, node.lineno, "二维数值重合，核对量纲：" + detail)
        self.generic_visit(node)

    visit_List = visit_Tuple

    def visit_BinOp(self, node):
        s = static_text(node, self.constants)
        if s:
            self.audit.text(self.rel, node.lineno, s)
        self.generic_visit(node)

    visit_JoinedStr = visit_BinOp

    def registry_dispatch(self, node):
        """Expand the bounded profile registry; refuse an unvalidated interpolated import."""
        if self.rel != "common/registry.py" or self.function != "load" or len(node.args) != 1:
            return False
        expr = node.args[0]
        if (not isinstance(expr, ast.JoinedStr) or len(expr.values) != 2
                or not isinstance(expr.values[0], ast.FormattedValue) or static_text(expr.values[1], {}) != ".character"):
            return False
        variable = expr.values[0]
        if not isinstance(variable.value, ast.Name) or variable.conversion != -1 or variable.format_spec:
            return False
        key = variable.value.id
        body = self.scope.body
        pos = next((i for i, n in enumerate(body) if isinstance(n, ast.Assign) and n.value is node), None)
        if pos is None or not pos or pos + 1 >= len(body):
            return False
        prior = {n.targets[0].id: ast.unparse(n.value) for n in body[:pos]
                 if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
        if (prior.get(key) != f"validate_name({key})" or prior.get("root") != f"profile({key})"
                or prior.get("info") != f"importlib.util.find_spec({key})"
                or self.aliases.get("PROJECT") != "common.paths.PROJECT" or not self.audit.anchored):
            return False
        routines = {n.name: n.body for n in self.audit.trees[self.rel].body if isinstance(n, ast.FunctionDef)}
        validator = routines.get("validate_name", ())
        profile = routines.get("profile", ())
        if not any(rejects(n, f"not {key}.isidentifier()") for n in validator):
            return False
        if (not profile or ast.unparse(profile[0]) != f"root = PROJECT / validate_name({key})"
                or not any(rejects(n, f"{key} not in characters()") for n in profile)
                or not any(rejects(n, "not path.is_file()", "path.resolve() != path")
                           for stmt in profile if isinstance(stmt, ast.For) for n in stmt.body)
                or ast.unparse(profile[-1]) != "return root"):
            return False
        target = qualified(body[pos].targets[0], {})
        for guard, expected in ((body[pos-1], "Path(info.origin).resolve() != root / '__init__.py'"),
                                (body[pos+1], f"Path({target}.__file__).resolve() != root / 'character.py'")):
            if not rejects(guard, expected):
                return False
        for role in sorted(self.audit.characters):
            if not role.startswith((".", "_")):
                self.edge(node, role + ".character", dynamic=True, dispatch=True)
                for member in ("__init__.py", "character.py"):
                    if role + "/" + member not in self.audit.nodes:
                        self.issue("missing", node, role + "/" + member, "无法核验")
        return True

    def local_packages(self, node):
        """Prove a guarded package loader and its call sites, not the name of its file."""
        if self.rel != "common/native_entry.py" or self.scope is None:
            return False
        body = self.scope.body
        if (len(body) < 4 or ast.unparse(body[0]) != "init = root / name / '__init__.py'"
                or not rejects(body[1], "not name.isidentifier()", "init.resolve() != init",
                               "not init.is_file()", "name in sys.modules")
                or not isinstance(body[2], ast.Assign) or body[2].value is not node
                or [ast.unparse(a) for a in node.args] != ["name", "init"]
                or [ast.unparse(k) for k in node.keywords] != ["submodule_search_locations=[str(init.parent)]"]
                or not rejects(body[3], "spec is None", "spec.loader is None")
                or [ast.unparse(x) for x in body[4:]] != ["module = importlib.util.module_from_spec(spec)",
                                                           "sys.modules[name] = module", "spec.loader.exec_module(module)"]):
            return False
        tree = self.audit.trees[self.rel]
        callers = {n for n in ast.walk(tree) if isinstance(n, ast.Call) and qualified(n.func, {}) == self.function}
        targets = set()
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            authorized = rooted = validated = False
            for stmt in fn.body:
                if rejects(stmt, "'bpy' not in sys.modules", "os.environ.get('MODELGEN_NATIVE') != '1'",
                           "os.environ.get('MODELGEN_ALLOW_BUILD') != 'YES'"):
                    authorized = True
                if isinstance(stmt, ast.Assign) and any(qualified(t, {}) == "root" for t in stmt.targets):
                    rooted = self.local_path(stmt.value) == Path(".")
                if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                    continue
                call = stmt.value
                if ast.unparse(call) == "registry.profile(name)":
                    validated = True
                if call not in callers:
                    continue
                if not authorized or not rooted or len(call.args) != 2 or qualified(call.args[0], {}) != "root":
                    return False
                if static_text(call.args[1], {}) == "common":
                    targets.add("common")
                elif validated and qualified(call.args[1], {}) == "name":
                    targets.update(c for c in self.audit.characters if not c.startswith((".", "_")))
                else:
                    return False
                callers.remove(call)
        if callers or not targets:
            return False
        self.native_loader = body[-1].value
        for name in sorted(targets):
            self.edge(node, name, dynamic=True, dispatch=True)
            if name + "/__init__.py" not in self.audit.trees:
                self.issue("missing", node, name + "/__init__.py", "无法核验")
        return True

    def authorized_runner(self, node):
        """Trace command variables through local wrappers to their guarded executable and -P."""
        if self.rel != "common/compiler.py" or not self.scope or not node.args:
            return False
        funcs = {n.name: n for n in self.audit.trees[self.rel].body if isinstance(n, ast.FunctionDef)}
        targets = {}

        def trace(fn, expr, where, seeking_prefix=False, seen=frozenset()):
            if expr in seen:
                return False
            seen = seen | {expr}
            if isinstance(expr, ast.Name):
                for stmt in reversed(fn.body):
                    if stmt.lineno >= where.lineno or not isinstance(stmt, ast.Assign):
                        continue
                    target = stmt.targets[0]
                    if isinstance(target, ast.Tuple) and qualified(target.elts[0], {}) == expr.id:
                        factory = funcs.get(qualified(stmt.value.func, {})) if isinstance(stmt.value, ast.Call) else None
                        if not seeking_prefix or not factory or not isinstance(factory.body[-1], ast.Return):
                            return False
                        result = factory.body[-1].value
                        if not isinstance(result, ast.Tuple) or not isinstance(result.elts[0], ast.List):
                            return False
                        flags = {static_text(x, {}) for x in result.elts[0].elts}
                        return ({"--factory-startup", "--disable-autoexec"} <= flags
                                and bool(flags & {"-b", "--background"})
                                and any(rejects(s, "os.environ.get('MODELGEN_ALLOW_BUILD') != 'YES'") for s in factory.body)
                                and any(rejects(s, "not exe.is_absolute()", "not exe.is_file()") for s in factory.body))
                    if qualified(target, {}) == expr.id:
                        return trace(fn, stmt.value, stmt, seeking_prefix, seen)
                params = [p.arg for p in fn.args.args]
                if expr.id not in params:
                    return False
                index = params.index(expr.id)
                sites = [(caller, call) for caller in funcs.values() for call in ast.walk(caller)
                         if isinstance(call, ast.Call) and qualified(call.func, {}) == fn.name]
                return bool(sites) and all(len(call.args) > index and trace(caller, call.args[index], call, seeking_prefix, seen)
                                           for caller, call in sites)
            if not isinstance(expr, (ast.List, ast.Tuple)) or seeking_prefix:
                return False
            if not expr.elts or not isinstance(expr.elts[0], ast.Starred):
                return False
            if not trace(fn, expr.elts[0].value, where, True, seen):
                return False
            flags = [static_text(element, {}) for element in expr.elts]
            if "--" not in flags:
                return False
            flags = flags[:flags.index("--")]
            scripts = [i for i, f in enumerate(flags) if f in {"-P", "--python"}]
            if len(scripts) != 1 or scripts[0] + 1 >= len(flags) or "--python-expr" in flags:
                return False
            arg = expr.elts[scripts[0] + 1]
            script = self.local_path(arg)
            if not script or script.parent != Path("common") or script.as_posix() not in self.audit.trees:
                return False
            targets[arg] = module_name(script)
            return True

        ok = trace(self.scope, node.args[0], node)
        for arg, module in targets.items():
            self.edge(arg, module, dynamic=True)
        return ok and bool(targets)

    def visit_Call(self, node):
        name = qualified(node.func, self.aliases)
        arg = static_text(node.args[0], self.constants) if node.args else None
        if name in self.defined and not self.guard:
            self.calls[self.function].add(name)
        receiver, _, method = name.rpartition(".")
        if ((receiver == "sys.path" and method in {"insert", "append", "extend", "__setitem__", "__iadd__"})
                or name == "site.addsitedir"
                or (name == "setattr" and len(node.args) > 1 and qualified(node.args[0], self.aliases) == "sys"
                    and static_text(node.args[1], self.constants) == "path")):
            self.issue("path", node)
        if self.tool and name in {"importlib.util.find_spec", "pkgutil.get_loader", "sys.modules.get"} and arg in BACKENDS:
            self.issue("tool_backend", node, arg)
        if name in {"importlib.import_module", "__import__", "builtins.__import__", "runpy.run_module"}:
            if arg:
                self.issue("dynamic", node, name)
                if arg.startswith("."):
                    scope = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == "package"), None)
                    package = self.package if qualified(scope, {}) == "__package__" else static_text(scope, self.constants)
                    try:
                        arg = resolve_name(arg, package)
                    except ImportError:
                        self.issue("missing", node, confidence="无法核验")
                self.edge(node, arg, dynamic=True)
            elif name != "importlib.import_module" or not self.registry_dispatch(node):
                self.issue("dynamic", node, name, "无法核验")
        if name in {"pathlib.Path", "os.path.join", "open"} or method in {"joinpath", "with_name"}:
            for expr in node.args:
                value = static_text(expr, self.constants)
                if not value:
                    continue
                if normalized(value) in OLD_NAMES:
                    self.issue("old", node)
                if self.tool and Path(value).name in self.audit.tool_files:
                    self.issue("tool_local", node, Path(value).name)
        if name == "runpy.run_path" or method == "spec_from_file_location":
            if method != "spec_from_file_location" or not self.local_packages(node):
                self.issue("tool_local" if self.tool else "delegate", node, name, "无法核验")
        if (name in {"exec", "eval", "builtins.exec", "builtins.eval", "os.system", "os.popen"}
                or method in {"SourceFileLoader", "SourcelessFileLoader", "load_source"}
                or (method == "exec_module" and node is not getattr(self, "native_loader", None))
                or (name.startswith("subprocess.") and not self.authorized_runner(node))):
            self.issue("tool_local" if self.tool else "delegate", node, name)
        self.generic_visit(node)


SECTIONS = {
    "structure": ("目录与入口", {"root", "test", "studio", "prototype", "role_json", "old", "syntax", "empty",
                                "unowned", "read", "data", "absolute"}),
    "imports": ("依赖与装配边界", {"delegate", "tool_local", "tool_backend", "guard", "eager_backend", "missing",
                                "dynamic", "boundary", "path"}),
    "core": ("同名核心与实现重合", {"owner", "copy"}),
    "design": ("角色参数与公共层", {"table", "role", "feature", "color", "coordinate"}),
}


def ownership(doc):
    """A small directed overview; distinguish dispatch from a hard reference to a role."""
    counts = Counter()
    for edge in doc["edges"]:
        source = edge["file"].partition("/")[0]
        target = edge["target"].partition(".")[0]
        if edge["kind"] == "local" and source != target:
            marker = "注册展开" if edge["dispatch"] else "显式依赖"
            counts[source, target, marker] += 1
    return [f"{a} → {b}（{k} {n}）" for (a, b, k), n in sorted(counts.items())]


def workorder(doc, mode="all"):
    s = doc["summary"]
    lines = ["# 生产源码 · 人工审查工单", "",
             "此清单只定位源码，不能替代实际冷建与成片审阅。先核对直接跨层依赖，再对照同构函数和原始参数。", "",
             f"Python 可解析 {s['parsed']}/{s['python']}；导入边 {s['edges']}；需核对位置 {s['findings']}；另附人工对照 {s['review_groups']} 组。",
             "", "## 装配路径（静态调用位置，不是执行记录）", "",
             *[f"{i}. `{s['file']}:{s['line']}` → `{s['target']}`" for i, s in enumerate(doc["assembly"], 1)],
             "", "## 跨层结构", "", *["- " + item for item in ownership(doc)], "",
             "以下 L 表示角色入口内的常量声明行 → 分区绑定行（问号为缺失），完整表名见 `purity_audit.json`。", ""]
    for char, items in sorted(doc["parameter_bindings"].items()):
        lines.append(f"- `{char}/character.py` → " + ", ".join(
            f"`{t['section']}`（L{t['line'] or '?'} → {t['binding'] or '?'}）" for t in items))
    lines.extend(["", "## 固定抬臂校正输入", "", "按相对路径、字节数和 SHA-256 核对，未解包或执行。", ""])
    for item in doc["pose_inputs"]:
        status = "一致" if item["verified"] else "未通过"
        lines.append(f"- {status}：`{item['path']}`  |  期望 {item['bytes']} 字节  |  `{item['sha256']}`")
    lines.extend(["", "## 清单边界（报告生成前）", ""])
    for key, label in INVENTORY.items():
        item = doc["inventory"][key]
        lines.append(f"- {label}：{item['files']} 件，{item['bytes']} 字节。")
    for section in sorted(SECTIONS, key=lambda k: k != mode):
        title, rules = SECTIONS[section]
        lines.extend(["", "## " + title, ""])
        findings = [item for item in doc["findings"] if item["rule"] in rules]
        if not findings:
            lines.append("当前源码未发现对应规则命中。")
        for f in findings:
            detail = " · " + f["detail"] if f["detail"] else ""
            lines.append(f"- `{f['file']}:{f['line']}` **{f['rule']}** [{f['confidence']}{detail}] {f['fix']}")
    lines.extend(["", "## 人工对照 · 声明、遮罩与低特异性数值", ""])
    for obs in doc["observations"]:
        positions = ", ".join(map(str, obs["lines"]))
        lines.append(f"- `{obs['file']}:{positions}` {obs['detail']}")
    lines.extend(["", "## 人工对照 · 同式计算与直接转发", "",
                  "下列结构相似不一定是同一个算法；若包含制作逻辑，仍应抽回唯一公共实现。", ""])
    for group in doc["overlaps"]:
        if not group["algorithm"]:
            locations = [f"`{x['file']}:{x['line']}` {x['name']}" for x in group["locations"]]
            lines.append("- " + group["mode"] + "：" + " ↔ ".join(locations))
    unlinked = [x["file"] for x in doc["nodes"] if x.get("load") == "unlinked"]
    if unlinked:
        lines.extend(["", "## 尚未连入声明入口的源码", "", *[f"- `{file}`" for file in unlinked]])
    lines.extend(["", "## 证据限制", "", *("- " + x for x in doc["limits"])])
    return "\n".join(lines) + "\n"


def graph(doc):
    """Line maps and dependency rows share the same file indices; no external renderer."""
    present = {n["file"] for n in doc["nodes"]}
    absent = sorted({f["file"] for f in doc["findings"]} - present)
    nodes = doc["nodes"] + [{"file": x, "lines": 0, "module": None} for x in absent]
    index = {n["module"]: str(i) for i, n in enumerate(nodes, 1) if n["module"]}
    marks, links, notes = defaultdict(list), defaultdict(set), defaultdict(set)
    for obs in doc["observations"]:
        for line in obs["lines"]:
            notes[obs["file"]].add((line, obs["detail"]))
    for group in doc["overlaps"]:
        if not group["algorithm"]:
            for loc in group["locations"]:
                notes[loc["file"]].add((loc["line"], group["mode"] + "：" + loc["name"]))
    for f in doc["findings"]:
        marks[f["file"]].append(f)
    for edge in doc["edges"]:
        if edge["kind"] == "stdlib":
            continue
        dest = index.get(edge["target"], edge["target"])
        flags = ("!" if edge["rules"] else "") + ("~" if edge["deferred"] else "")
        if edge["dispatch"]:
            flags += "↗"
        links[edge["file"]].add(flags + dest)
    layers = ownership(doc)
    width = 1310
    top = 153 + max(len(layers), len(doc["assembly"])) * 23
    height = top + len(nodes) * 28 + 38
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="#f5f7fa"/><g font-family="sans-serif" fill="#1e3246" font-size="14">',
           f'<text x="20" y="32" font-size="21">生产源码结构  /  {len(nodes)} 个位置 · {len(doc["findings"])} 条待审线索 · {doc["summary"]["review_groups"]} 组对照</text>',
           '<text x="20" y="59">红线为待审行；蓝点为对照行；! 需审查的依赖；~ 延迟导入；↗ 注册分派；? 入口未连入。标准库省略；悬停看明细。</text>',
           '<text x="20" y="88" font-weight="bold">跨层关系 / 注册展开不等于写死角色依赖</text>',
           '<text x="625" y="88" font-weight="bold">装配路径 / 源码声明，不代表实际执行</text>']
    for i, step in enumerate(doc["assembly"]):
        label = f"{i+1}.  {step['file']}:{step['line']}   →   {step['target']}"
        svg.append(f'<text x="645" y="{113+i*23}" fill="#285772">{escape(label)}</text>')
    for row, label in enumerate(layers):
        svg.append(f'<text x="40" y="{113+row*23}" fill="#285772">{escape(label)}</text>')
    svg.extend([f'<text x="20" y="{top}">编号　源码归属</text><text x="470" y="{top}">行数　　 待审</text>',
                f'<text x="600" y="{top}">首行　　　　　　　　　　　　　末行</text><text x="850" y="{top}">→ 目标编号 / 模块</text>'])
    for i, node in enumerate(nodes, 1):
        file, size = node["file"], node["lines"]
        hits = marks[file]
        deps = ", ".join(sorted(links[file]))
        y = top + 28 * i
        label = ("? " if node.get("load") == "unlinked" else "") + file
        while sum(2 if unicodedata.east_asian_width(ch) in "FW" else 1 for ch in label) > 44:
            label = label[1:]
        if not label.endswith(file):
            label = "…" + label
        svg.extend([f'<g><title>{escape(file)} → {escape(deps)}</title>',
                    f'<text x="20" y="{y}">{i}</text><text x="67" y="{y}">{escape(label)}</text>',
                    f'<text x="470" y="{y}">{size}</text><text x="545" y="{y}">{len(hits)}</text>',
                    f'<rect x="600" y="{y-11}" width="220" height="10" rx="4" fill="#c8dfe1"/>',
                    f'<text x="850" y="{y}">{escape(deps if len(deps)<48 else deps[:45]+"…")}</text>'])
        for line, detail in sorted(notes[file]):
            x = 600 + round(218 * max(0, line - 1) / max(1, size - 1))
            svg.append(f'<circle cx="{x}" cy="{y-6}" r="3" fill="#285772"><title>L{line} {escape(detail)}</title></circle>')
        for hit in hits:
            x = 600 + round(218 * max(0, hit["line"] - 1) / max(1, size - 1))
            svg.append(f'<rect x="{x}" y="{y-14}" width="3" height="16" fill="#b42331"><title>L{hit["line"]} {hit["rule"]}</title></rect>')
        svg.append("</g>")
    return "\n".join([*svg, "</g></svg>", ""])


def main():
    parser = argparse.ArgumentParser(description="只读检查指定源码树，不导入被审计模块。")
    parser.add_argument("--root", type=Path, required=True, help="项目根目录")
    parser.add_argument("--out", type=Path, required=True, help="独立报告目录，建议位于根目录的 .build 下")
    parser.add_argument("--mode", choices=["all", *SECTIONS], default="all",
                        help="优先展示一个查源主题；所有模式均保留全部审查内容")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("根目录不存在或不可读")
    try:
        root, out = args.root.resolve(), args.out.resolve()
        if out.is_relative_to(root) and not out.is_relative_to(root / ".build"):
            parser.error("项目内的报告只能写入根 .build 下的专用目录")
        if args.out.absolute() != out:
            parser.error("报告目录包含路径重定向或父级跳转")
        doc = Audit(root).report()
        outputs = {"purity_audit.json": json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                   "purity_workorder.md": workorder(doc, args.mode), "purity_graph.svg": graph(doc)}
        args.out.mkdir(parents=True, exist_ok=True)
        for name, body in outputs.items():
            target = out / name
            if target.is_symlink() or target.resolve() != target or (target.exists() and target.stat().st_nlink != 1):
                parser.error("报告目标不能为重定向或共享硬链接")
        for name, body in outputs.items():
            (out / name).write_text(body, encoding="utf-8")
    except OSError as error:
        parser.error(f"报告读写失败：{type(error).__name__}")
    print(json.dumps({**doc["summary"], "outputs": list(outputs)}))
    return int(bool(doc["findings"]))


if __name__ == "__main__":
    raise SystemExit(main())
