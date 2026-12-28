"""只读分析 DSH 公开技术消息；仅输出固定词表、轮标、匿名定位及受限表格量值。

python -B dsh_miner.py --db sessions.sqlite --keyword workspace --out report
请先限定获授权的工作区和事件区间。压缩记录用 Python 3.14 标准库。
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import struct
import zlib
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any, NamedTuple

try:
    from compression import zstd
except ImportError:
    zstd = None

DEFAULT_DB = Path.home() / ".dsh" / "sessions" / ".segments" / "sessions.sqlite"
MAX_EVENT = 4 * 1024 * 1024
WINDOW = 240  # 只计轮标局部，不将长答复中所有话题强行分给每一轮。


class Topic(NamedTuple):
    name: str
    terms: str
    rule: str
    check: str


TOPICS = {
    "A": Topic("分区对照", "三视图 热力图 MAE IoU 对齐 轮廓 局部误差 叠图 审图",
               "全图误差不能替代同位置的局部对照。",
               "固定尺度与裁切，逐视图列出前后景交并比、各区误差及有效像素数；无重叠像素标缺测。"),
    "B": Topic("面部与眼部", "眼睑 眼白 眼睛 虹膜 眼皮 瞳孔 亮白 眼裂 眼眶 嘴角 嘴部 脸型 下巴 鼻尖",
               "眼部代理量与脸型轮廓要分开复查。",
               "同一曝光下分别量左右眼可见面积、眼睑遮挡率及嘴角偏差，附区域边界和单位。"),
    "C": Topic("发束形体", "发冠 发束 发片 发丝 发梢 刘海 头发 包络 发缝 曲率 硬折 红线",
               "发束边缘要从几何回投，不能把手描线当拟合结果。",
               "分视图给出边界距离中位数和高分位、每束最大折角及对应段号；遮挡区域另列。"),
    "D": Topic("体态与局部", "大腿 膝盖 膝部 侧厚 体态 手指 手部 肩颈 肩部 关节 头身比 腿部",
               "正视宽度与侧面厚度须在同一高度核对。",
               "对照同名截面宽厚、关节折角与指间净距；缺正交视图时不得填补深度。"),
    "E": Topic("接触与拓扑", "交叠 穿插 相交 自交 重叠 非流形 穿模 悬空 净距 水密 接缝",
               "跨网格相交、网格自交与接触间隙不是一个指标。",
               "分别列相交物体对、相交面片对、自交面数和最小净距，保留排除项与位置索引。"),
    "F": Topic("动作与表情", "表情 眨眼 闭眼 漏白 驱动 骨骼 绑定 权重 姿态 形态键 变形",
               "静态正确不说明动作与表情可用。",
               "逐项记录激活、极值与复位，列出通过数/检查数、漏白像素数和无效驱动数。"),
    "G": Topic("视角与遮挡", "侧面 背面 顶视 侧脸 俯视 仰视 侧视 背视 遮挡 死角 斜侧",
               "正面通过不能代替侧背和遮挡区验收。",
               "列应看/已看视角数与不可见区；补齐对应局部视图或标为待复核，不从单视图断言。"),
    "H": Topic("隔离交付", "冷开 冷重开 重开 冷启 打包 缺失外部 贴图 交付 发布 回滚",
               "候选与交付隔离，另存后重新打开复查。",
               "另列未打包资源、缺失引用、失效驱动和回归失败数；未实测项不得写零或通过。"),
}

# 仅认独立 R 标记；并列省略前缀时只认明确的加号，不展开范围或局部评审序号。
ROUND = re.compile(
    r"(?<![a-z0-9_./\\])r(?:ound)?[ \t]?0?([1-9][0-9]?)"
    r"(?:[ \t]*[+＋][ \t]*r?0?([1-9][0-9]?))?(?![a-z0-9_/\\]|\.[a-z0-9])", re.I | re.ASCII,
)
SENSITIVE = re.compile(
    r"<(?:system|developer|agent-instructions)|(?:system|developer)\s*[:：]|系统提示|私钥|密钥|密码|口令|"
    r"api[_ -]?key|bearer\s+|password|secret|authorization:|(?:token|cookie)\s*[:=]|BEGIN [A-Z ]*PRIVATE",
    re.I,
)
LINK = re.compile(r"\[([^\]\n]{1,250})\]\([^\n]{0,800}?\)")
PATH_OR_URL = re.compile(
    r"https?://\S+|(?:[a-z]:|\.{1,2})[/\\]\S+|(?<![a-z0-9_.-])[a-z0-9_.-]{0,255}[/\\][a-z_./\\][a-z0-9_./\\-]*",
    re.I | re.ASCII,
)


def positive(value: Any) -> int | None:
    return value if type(value) is int and 0 < value < 2**63 else None


def decode(codec: int, raw: bytes | str | None, stats: Counter) -> dict | None:
    if raw is None:
        stats["oversize_or_null"] += 1
        return None
    if codec == 1:
        if zstd is None:
            stats["zstd_unavailable"] += 1
            return None
        try:
            decoder = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 23})
            raw = decoder.decompress(raw, max_length=MAX_EVENT + 1)
            if len(raw) > MAX_EVENT or not decoder.eof or decoder.unused_data:
                raise ValueError
        except (TypeError, ValueError, zstd.ZstdError):
            stats["bad_frame"] += 1
            return None
    elif codec != 0:
        stats["unknown_codec"] += 1
        return None
    try:
        doc = json.loads(raw)
        if not isinstance(doc, dict):
            raise ValueError
    except (ValueError, TypeError, RecursionError):
        stats["bad_json"] += 1
        return None
    stats["decoded_zstd" if codec else "decoded_plain"] += 1
    return doc


def public_message(kind: str, data: dict) -> tuple[str, str] | None:
    """白名单：用户正文与模型公开答复；不访问思考、调用参数、工具结果及注入消息。"""
    user = kind == "user/message"
    msg = data if user else data.get("message")
    if not isinstance(msg, dict) or data.get("interrupted"):
        return None
    role, source = ("user", "user") if user else ("assistant", "model")
    src = msg.get("source")
    if msg.get("role") != role or not isinstance(src, dict) or src.get("kind") != source:
        return None
    content = msg.get("content")
    if not isinstance(content, list):
        return None
    text = "\n".join(p["text"] for p in content if isinstance(p, dict)
                     and p.get("type") == "text" and isinstance(p.get("text"), str))
    if not text or SENSITIVE.search(text):
        return None
    # 保留可见链接标题、丢掉地址；跳过代码块与引文，防止把日志路径计成轮次。
    lines = []
    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            line = ""
        if fenced or line.lstrip().startswith(">"):
            line = ""
        line = LINK.sub(r"\1", line)
        line = re.sub(r"(?i)(?<![a-z0-9_/])(r[0-9]{1,2})/(?=r\d)", r"\1＋", line)
        lines.append(PATH_OR_URL.sub(" ", line))
    return role, "\n".join(lines)


def anchors(text: str, count: int) -> tuple[list[dict], int]:
    """以相邻轮标中点缩小观察窗；不将多轮比较认作任一轮独立结论。"""
    matches = list(ROUND.finditer(text))
    labels = [set(int(s) for s in m.groups() if s) for m in matches]
    all_ids = {n for group in labels for n in group}
    if not all_ids:
        return [], 0
    scope = "single" if len(all_ids) == 1 else "joint" if all(g == all_ids for g in labels) else "mixed"
    contexts = defaultdict(list)
    occurrences = 0
    for i, (m, group) in enumerate(zip(matches, labels)):
        start = (matches[i - 1].end() + m.start()) // 2 if i else 0
        end = (m.end() + matches[i + 1].start()) // 2 if i + 1 < len(matches) else len(text)
        nearby = text[max(start, m.start() - WINDOW):min(end, m.end() + WINDOW)].casefold()
        for n in group:
            if n <= count:
                contexts[n].append(nearby)
                occurrences += 1
    records = []
    for n, blocks in sorted(contexts.items()):
        sample = "\n".join(blocks)
        signals = {}
        for key, topic in TOPICS.items():
            hits = [term for term in topic.terms.split() if term.casefold() in sample]
            if hits:
                signals[key] = hits
        records.append({"round": n, "scope": scope, "occurrences": len(blocks), "signals": signals})
    return records, occurrences


# 量值只读结构明确的公开表格，不从普通正文扫数字，也不导出任意列头和单元格。
METRICS = (
    ("左眼 MAE", ("左眼", "MAE"), ""), ("右眼 MAE", ("右眼", "MAE"), ""),
    ("嘴部 MAE", ("嘴", "MAE"), ""), ("正面 MAE", ("正面", "MAE"), ""),
    ("背面 MAE", ("背面", "MAE"), ""), ("侧面 MAE", ("侧", "MAE"), ""),
    ("大腿厚度", ("大腿", "厚度"), "mm"),
    ("跨网格相交三角对", ("不同", "网格", "相交", "三角"), "对"),
    ("跨网格相交对", ("不同", "网格", "相交", "对"), "对"),
    ("曲率风险", ("曲率", "风险"), ""), ("自交", ("自交",), ""),
    ("无效驱动", ("无效", "驱动"), ""), ("外部缺失", ("缺失", "外部"), ""),
    ("表情检查", ("表情",), "项"),
)
VALUE = re.compile(r"([0-9]{1,3}(?:[.][0-9]{1,5})?)(mm|对|个|束|项)?")


def measurement(cell: str, label: str, unit: str) -> dict | None:
    cell = re.sub(r"[ *`\t✓✔✅]", "", cell)
    if label == "跨网格相交三角对" and re.fullmatch(r"[0-9]{1,3},[0-9]{3}→[0-9]{1,3}", cell):
        cell = cell.replace(",", "")
    operator = "→" if "→" in cell else "/" if "/" in cell else ""
    if (label == "表情检查") != (operator == "/"):
        return None
    parts = cell.split(operator) if operator else [cell]
    if len(parts) > 2:
        return None
    values = []
    for part in parts:
        match = VALUE.fullmatch(part)
        if not match and label == "跨网格相交三角对" and re.fullmatch(r"[0-9]{4,6}", part):
            values.append(int(part))
            continue
        if not match or (unit == "mm" and match[2] != "mm"):
            return None
        if unit != "mm" and match[2] == "mm":
            return None
        number = float(match[1]) if "." in match[1] else int(match[1])
        if "MAE" in label and number > 255:
            return None
        values.append(number)
    if operator == "/":
        if not all(type(v) is int for v in values) or not values[1] or values[0] > values[1]:
            return None
    return {"operator": operator, "values": values}


def table_metrics(text: str, linked: set[int]) -> list[dict]:
    results = []
    headers = []
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not (line.startswith("|") and line.endswith("|")):
            headers = []
            continue
        cells = [s.strip() for s in line[1:-1].split("|")]
        if not headers:
            headers = cells
            continue
        if len(headers) != len(cells) or not cells[0]:
            continue
        for name, terms, unit in METRICS:
            if not all(term in cells[0] for term in terms):
                continue
            for col, (head, cell) in enumerate(zip(headers[1:], cells[1:]), 2):
                if any(w in head for w in ("目标", "阈值", "预算", "上限", "要求")):
                    continue
                value = measurement(cell, name, unit)
                if not value:
                    continue
                ids = sorted({int(s) for m in ROUND.finditer(head) for s in m.groups() if s})
                if ids and not set(ids).issubset(linked):
                    continue
                hint = next((w for w in ("实测", "本轮", "结果", "发布", "基线") if w in head), None)
                if not ids and hint is None:
                    continue
                results.append({"line": line_no, "column": col, "metric": name, "unit": unit,
                                "rounds_in_header": ids, "column_hint": hint, **value})
            break
    return results


def candidates(conn, keyword, start, end):
    # 同工作区的子任务通常继承主会话片段；先去子任务，剩余复用片段再按正文去重。
    rows = conn.execute("""
        SELECT session_id, header FROM sessions
        WHERE length(header) <= 1048576
        ORDER BY last_opened_at DESC, session_id
    """)
    for sid, raw in rows:
        try:
            header = json.loads(raw)
        except (TypeError, ValueError, RecursionError):
            continue
        if not isinstance(header, dict) or header.get("delegationDepth", 0) != 0:
            continue
        fields = [header.get(k) for k in ("cwd", "workingDir", "workspace", "name", "title")]
        if not any(isinstance(x, str) and keyword in x.casefold() for x in fields):
            continue
        exists = conn.execute("""
            SELECT 1 FROM session_events WHERE session_id=? AND seq BETWEEN ? AND ?
            AND type IN ('user/message','assistant/message') LIMIT 1
        """, (sid, start, end)).fetchone()
        if exists:
            yield sid


# 指令不等于研发版本，不能借此补版本表的空行。
DIRECTIVE = re.compile(r"(?:指令[ 号：:#第]*0?([1-9][0-9]?)|第[ ]*0?([1-9][0-9]?)[ ]*号?指令)(?![0-9A-Za-z_.])")


def instruction_index(text, count):
    found = {}
    for tag in DIRECTIVE.finditer(text):
        num = int(tag.group(1) or tag.group(2))
        if num>count:
            continue
        context = text[max(0,tag.start()-WINDOW):tag.end()+WINDOW].casefold()
        subset = found.setdefault(num,set())
        for code, topic in TOPICS.items():
            if any(term.casefold() in context for term in topic.terms.split()):
                subset.add(code)
    return [{"number":k,"topics":sorted(v)} for k,v in sorted(found.items())]


def scan(conn, sid, number, start, end, count, stats, seen, evidence, directives):
    stream = conn.execute("""
        SELECT seq, type, codec,
               CASE WHEN length(CAST(data AS BLOB)) <= ? THEN CAST(data AS BLOB) END
        FROM session_events WHERE session_id=? AND seq BETWEEN ? AND ?
        AND type IN ('turn/start','turn/end','user/message','assistant/message') ORDER BY seq
    """, (MAX_EVENT, sid, start, end))
    turn = None
    for seq, kind, codec, raw in stream:
        stats["events"] += 1
        doc = decode(codec, raw, stats)
        if kind.startswith("turn/"):
            turn = positive(doc.get("turn")) if doc and kind == "turn/start" else None
            continue
        if not doc or not positive(seq):
            continue
        public = public_message(kind, doc)
        if not public:
            stats["non_public_or_filtered"] += 1
            continue
        stats["public_messages"] += 1
        role, text = public
        for tag in instruction_index(text, count):
            directives.append(dict(tag,session=number,seq=seq,turn=positive(doc.get("turn")) or turn,role=role))
        hits, occurrences = anchors(text, count)
        if not hits:
            stats["no_eligible_marker"] += 1
            continue
        # 归一化文本仅在内存中做精确判重，永不写入文件、调试日志或异常。
        key = (role, " ".join(text.casefold().split()))
        if key in seen:
            stats["duplicate_messages"] += 1
            continue
        seen.add(key)
        stats["marker_occurrences"] += occurrences
        stats["unique_event_rounds"] += len(hits)
        stats["unique_topic_hits"] += sum(len(h["signals"]) for h in hits)
        metrics = table_metrics(text, {h["round"] for h in hits}) if role == "assistant" else []
        evidence.append({"session": number, "seq": seq, "turn": positive(doc.get("turn")) or turn,
                         "role": role, "anchors": hits, "table_metrics": metrics})


STATES = {"missing": "无显式轮标", "marker": "轮标无邻近主题", "mixed": "仅联合或对照",
          "user": "仅有单轮要求", "assistant": "有单轮答复"}
PROBLEMS = ("bad_frame", "bad_json", "oversize_or_null", "unknown_codec", "zstd_unavailable")


def summarize(evidence, count):
    rows = [{"round": n, "state": "missing", "event_ids": [], "topics": {}} for n in range(1, count + 1)]
    grades = list(STATES)
    for index, event in enumerate(evidence, 1):
        for hit in event["anchors"]:
            row = rows[hit["round"] - 1]
            row["event_ids"].append(index)
            grade = event["role"] if hit["scope"] == "single" else "mixed"
            state = grade if hit["signals"] else "marker"
            if grades.index(state) > grades.index(row["state"]):
                row["state"] = state
            for topic in hit["signals"]:
                counts = row["topics"].setdefault(topic, {"assistant": 0, "user": 0, "mixed": 0})
                counts[grade] += 1
    classes = {key: [r["round"] for r in rows if r["state"] == key] for key in STATES}
    tagged = count - len(classes["missing"])
    topical = tagged - len(classes["marker"])
    counts = {"explicit": tagged, "topical": topical, "standalone_reply": len(classes["assistant"])}
    coverage = {"requested": count, **counts, "by_state": classes,
                "percent": {k: round(100 * value / count, 2) for k, value in counts.items()}}
    return rows, coverage


def mine_sessions(db_path: Path, keyword: str = "blender", limit: int = 15, *,
                  from_seq: int = 1, until_seq: int | None = None, rounds: int = 38) -> dict[str, Any]:
    keyword = keyword.strip().casefold()
    end = (2**63 - 1) if until_seq is None else until_seq
    if not (keyword and positive(limit) and positive(from_seq) and positive(end) and from_seq <= end
            and positive(rounds) and rounds <= 99):
        raise ValueError("无效查询范围")
    stats = Counter({k: 0 for k in (*PROBLEMS, "events", "decoded_plain", "decoded_zstd",
                                    "public_messages", "non_public_or_filtered", "no_eligible_marker",
                                    "marker_occurrences", "duplicate_messages", "unique_event_rounds",
                                    "unique_topic_hits")})
    evidence, seen, directives = [], set(), []
    uri = Path(db_path).resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("BEGIN")
        ids = list(candidates(conn, keyword, from_seq, end))
        for number, sid in enumerate(ids[:limit], 1):
            scan(conn, sid, number, from_seq, end, rounds, stats, seen, evidence, directives)
    rows, coverage = summarize(evidence, rounds)
    status = "partial" if any(stats[k] for k in PROBLEMS) or len(ids) > limit else "ok"
    if not ids:
        status = "no_session"
    coverage["complete"] = status == "ok" and coverage["topical"] == rounds
    return {"schema": "dsh-miner/2", "status": status, "zstd_available": zstd is not None,
            "scope": {"matched": len(ids), "scanned": min(len(ids), limit), "limit": limit,
                      "from_seq": from_seq, "until_seq": until_seq, "window_chars": WINDOW},
            "basis": "公开文本共现，非现场复测。定位为会话内事件序号，非图像像素。",
            "confidence": {"single": "同条正文仅见一个轮号，主题是邻近词推断",
                           "joint": "并列轮号共享语境，不可拆分归因",
                           "mixed": "多轮或对照，只作候选线索",
                           "table_metrics": "历史表格转录，未复测；仅列标直接指定的轮号可归属"},
            "reference_pixels": None, "geometry_confidence": None,
            "stats": dict(stats), "coverage": coverage, "states": STATES, "rounds": rows,
            "topics": {k: t._asdict() for k, t in TOPICS.items()}, "evidence": evidence, "directives":directives}


# 无需字体、图形后端或第三方包。PNG 用灰度、轮号与字母编码，中文图例随报告提供。
GLYPHS = dict(zip("0123456789ABCDEFGHR-+/", (
    "75557", "26227", "71747", "71717", "55711", "74717", "74757", "71111", "75757", "75717",
    "25755", "65656", "74447", "65556", "74647", "74644", "74557", "55755", "65655",
    "00700", "02720", "11244",
)))


def coverage_png(report: dict) -> bytes:
    rows, cov = report["rounds"], report["coverage"]
    width, height = 574, 116 + 26 * len(rows)
    data = [bytearray([255]) * width for _ in range(height)]

    def box(x, y, w, h, shade):
        segment = bytes([shade]) * w
        for line in data[y:y + h]:
            line[x:x + w] = segment

    def mark(x, y, text, scale=2, shade=30):
        for char in text:
            for row, bits in enumerate(GLYPHS[char]):
                for bit in range(3):
                    if int(bits) & (4 >> bit):
                        box(x + scale * bit, y + scale * row, scale, scale, shade)
            x += 4 * scale

    box(0, 0, width, 56, 35)
    mark(28, 17, f"R01-R{len(rows):02d}", 4, 255)
    mark(width - 116, 17, f"{cov['topical']:02d}/{len(rows):02d}", 4, 255)
    for col, topic in enumerate(TOPICS):
        mark(112 + col * 58, 71, topic, 3)
    for row in rows:
        y = 98 + 26 * (row["round"] - 1)
        box(17, y, width - 34, 24, 237 if row["round"] % 2 else 247)
        mark(31, y + 5, f"R{row['round']:02d}", 3, 45 if row["event_ids"] else 145)
        for col, topic in enumerate(TOPICS):
            cell = row["topics"].get(topic)
            x = 94 + col * 58
            if not cell:
                mark(x + 19, y + 7, "-", 2, 180)
                continue
            fill = 42 if cell["assistant"] else 255 if cell["user"] else 175
            box(x, y + 2, 45, 20, 70 if cell["user"] else fill)
            box(x + 2, y + 4, 41, 16, fill)
            value = sum(cell.values())
            mark(x + 19, y + 7, str(value) if value < 10 else "+", 2, 255 if fill < 128 else 15)

    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    body = zlib.compress(b"".join(b"\0" + line for line in data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", body) + chunk(b"IEND", b"")


def rounds_str(values):
    return "、".join(f"R{x:02d}" for x in values) or "无"


def location(event):
    turn = event["turn"] or "?"
    return f"S{event['session']}/T{turn}/E{event['seq']}"


def document(r: dict) -> str:
    c, s, scope = r["coverage"], r["stats"], r["scope"]
    lines = ["# 研发轮次证据索引", "",
             f"**读取状态：{r['status']}**。只读快照，事件 {scope['from_seq']} 至 {scope['until_seq'] or '快照末尾'}（含）。"
             f"扫描 {scope['scanned']}/{scope['matched']} 个顶层会话，{s['events']} 条候选事件。", "",
             f"轮标 {c['explicit']}/{c['requested']}；邻近主题 {c['topical']}/{c['requested']}"
             f"（{c['percent']['topical']}%）；单轮公开答复 {c['standalone_reply']}/{c['requested']}。", "",
             f"{s['marker_occurrences']} 次显式轮标 → {s['unique_event_rounds']} 个事件×轮次 → "
             f"{s['unique_topic_hits']} 个事件×轮次×主题；跳过 {s['duplicate_messages']} 条重复正文。", "",
             "计数基于白名单正文，不代表该轮通过、完成或真实质量提高。未编号、单纯版号和文件路径不补轮。"
             f"每个轮标只看两侧各至多 {WINDOW} 字符；相邻标记在中点分界，联合及多轮比较另列。", ""]
    if r["status"] != "ok":
        lines += ["**读取不完整或无匹配，不能据空白断言不存在。** 缺少压缩支持时改用 Python 3.14。",
                  "；".join(f"{key}={s[key]}" for key in PROBLEMS), ""]
    for key, values in c["by_state"].items():
        lines.append(f"- {STATES[key]}：{rounds_str(values)}")
    lines += ["", "## 轮次 × 主题", "",
              " / ".join(f"{k} {v.name}" for k, v in TOPICS.items()), "",
              "深底：有单轮答复；空框：有单轮要求但无单轮答复；浅底：仅多轮关联。数字为不重复的关联事件数，"
              "加号为十条及以上，短线为缺测。横纵轴是主题与轮号，不是原画坐标。", "",
              "![研发轮次与主题矩阵](dsh_coverage.png)", "", "## 复核入口", "",
              "S 是本次匿名会话序号，T 是会话 turn（未知标 ?），E 是事件 seq。R 才是研发轮。"
              "用户项仅代表要求；答复与表格均是历史陈述，非独立实测。", "",
              "|定位|来源|范围|轮号与命中词|", "|---|---|---|---|"]
    names = {"single": "单轮", "joint": "联合", "mixed": "多轮或对照"}
    for event in r["evidence"]:
        origin = "要求" if event["role"] == "user" else "答复"
        for hit in event["anchors"]:
            terms = "；".join(k + ":" + "、".join(v) for k, v in hit["signals"].items()) or "无邻近主题"
            lines.append(f"|{location(event)}|{origin}|{names[hit['scope']]}|R{hit['round']:02d} {terms}|")
    lines += ["", "## 受限量值", "",
              "只取答复表格中已识别的指标；目标列不计。L/C 是正文行号和表内列号，未写 R 的列不推定归属。", "",
              "|事件·行·列|列标|指标|历史记录值|", "|---|---|---|---:|"]
    for event in r["evidence"]:
        for m in event["table_metrics"]:
            ref = f"{location(event)}·L{m['line']}·C{m['column']}"
            header = rounds_str(m["rounds_in_header"]) if m["rounds_in_header"] else m["column_hint"] or "未定"
            value = m["operator"].join(map(str, m["values"])) + m["unit"]
            lines.append(f"|{ref}|{header}|{m['metric']}|{value}|")
    lines += ["", "## 独立中文指令线索（不计入研发轮覆盖）", "",
              "仅记录可见的指令编号、邻近主题代码与匿名定位。序号相同也不能推定与 R 号一一对应。", "",
              "|编号|来源|位置|主题代码|", "|---:|---|---|---|"]
    for row in r.get("directives",[]):
        origin = "要求" if row["role"]=="user" else "答复"
        lines.append(f"|{row['number']}|{origin}|{location(row)}|{','.join(row['topics']) or '—'}|")
    return "\n".join(lines) + "\n"


def tickets(r: dict) -> str:
    lines = ["# 复核工单", "",
             "这是从主题映射出的复核要求，不是自动判定的缺陷。先取同尺度证据，再比较；没有原画或复测就写缺测。", ""]
    if r["status"] != "ok":
        lines += [f"- [ ] 先解决读取状态 {r['status']}，核对范围与解码器，再重算覆盖率。", ""]
    for key in ("missing", "marker", "mixed", "user"):
        group = r["coverage"]["by_state"][key]
        if group:
            lines.append(f"- [ ] {STATES[key]}（{len(group)} 轮）：{rounds_str(group)}。逐轮补单轮证据或保持待核。")
    for key, topic in TOPICS.items():
        rows = [row for row in r["rounds"] if key in row["topics"]]
        if not rows:
            continue
        events = [e for e in r["evidence"] if any(key in a["signals"] for a in e["anchors"])]
        single = sum(row["topics"][key]["assistant"] > 0 for row in rows)
        lines += ["", f"## {key} · {topic.name}", "", topic.rule, "",
                  f"- 范围：{len(rows)} 个轮号，含单轮答复 {single} 轮；独立事件 {len(events)} 条。",
                  f"- 轮号：{rounds_str(row['round'] for row in rows)}。",
                  "- 复核：" + "、".join(location(e) for e in events) + "。",
                  f"- [ ] {topic.check}"]
    return "\n".join(lines) + "\n"


def write_reports(report: dict, out: Path, db_path: Path):
    files = {"dsh_mine.json": (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode(),
             "dsh_mine_report.md": document(report).encode(),
             "dsh_tickets.md": tickets(report).encode(), "dsh_coverage.png": coverage_png(report)}
    source = db_path.resolve(strict=True)
    out.mkdir(parents=True, exist_ok=True)
    # 先校验整批目标：拒绝输出目录里的数据库别名、软链接和硬链接。
    for name in files:
        path = out / name
        if (path.is_symlink() or path.resolve() == source
                or path.exists() and (not path.is_file() or path.stat().st_nlink > 1 or path.samefile(source))):
            raise ValueError("输出目标不安全")
    for name, payload in files.items():
        (out / name).write_bytes(payload)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="只读扫描授权 DSH 工作区，按正文研发轮标生成匿名证据。")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="获授权的本地 SQLite 库")
    ap.add_argument("--keyword", default="blender", help="顶层会话工作区或标题子串，不能留空")
    ap.add_argument("--limit", type=int, default=15, help="最多扫描的顶层会话数，不是轮数")
    ap.add_argument("--from-seq", type=int, default=1, help="每个选中会话的起始事件序号（含）")
    ap.add_argument("--until-seq", type=int, help="每个选中会话的结束事件序号（含）")
    ap.add_argument("--rounds", type=int, default=38, help="报告 R01 至该轮（1–99），不补缺号")
    ap.add_argument("--out", type=Path, help="匿名报告目录；省略时只显示摘要")
    args = ap.parse_args(argv)
    try:
        result = mine_sessions(args.db, args.keyword, args.limit, from_seq=args.from_seq,
                               until_seq=args.until_seq, rounds=args.rounds)
        if args.out:
            write_reports(result, args.out, args.db)
    except (sqlite3.Error, OSError, ValueError, OverflowError):
        print(json.dumps({"status": "error", "hint": "核对授权、库结构、序号区间及输出目录。"}, ensure_ascii=False))
        return 1
    print(json.dumps({"status": result["status"], "matched": result["scope"]["matched"],
                      "coverage_complete": result["coverage"]["complete"],
                      "scanned": result["scope"]["scanned"], "zstd_unavailable": result["stats"]["zstd_unavailable"],
                      "topical": result["coverage"]["topical"], "requested": args.rounds,
                      "standalone_reply": result["coverage"]["standalone_reply"]}))
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
