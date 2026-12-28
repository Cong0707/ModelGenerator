"""Record actual Python call sites, not the modules a recipe claims to use."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
import time

from .paths import PROJECT
from .evidence import write_json


@contextmanager
def trace_build(name, out, mode):
    monitor = sys.monitoring
    slot = next((k for k in range(5, -1, -1) if monitor.get_tool(k) is None),None)
    if slot is None:
        raise RuntimeError("没有空闲的解释器执行记录槽位")
    first = time.perf_counter()
    seen = {}
    ordered = []
    roots = {"common",name}
    @lru_cache(maxsize=None)
    def local(filename):
        if filename.startswith("<"):
            return None
        path = Path(filename)
        if not path.is_absolute() or not path.is_relative_to(PROJECT):
            return None
        rel = path.relative_to(PROJECT)
        return rel.as_posix() if rel.parts and rel.parts[0] in roots else None
    def entered(code,offset):
        file = local(code.co_filename)
        if file and code.co_name not in ("<module>","<genexpr>","<listcomp>","<dictcomp>"):
            key = (code.co_firstlineno, code.co_qualname)
            prior = seen.setdefault(file,set())
            if key not in prior:
                prior.add(key)
                ordered.append((file,*key))
        return monitor.DISABLE
    monitor.use_tool_id(slot,"production-call-evidence")
    monitor.register_callback(slot,monitor.events.PY_START,entered)
    monitor.set_events(slot,monitor.events.PY_START)
    complete=False
    try:
        yield
        complete=True
    finally:
        monitor.set_events(slot,0)
        monitor.register_callback(slot,monitor.events.PY_START,None)
        monitor.free_tool_id(slot)
        files={}
        for path,keys in sorted(seen.items()):
            origin = PROJECT/path
            files[path] = dict(sha256=hashlib.sha256(origin.read_bytes()).hexdigest(),
                               functions=[dict(line=line,qualified_name=fn) for line,fn in sorted(keys)])
        write_json(out/(mode+"_calls.json"),dict(name=name,mode=mode,complete=complete,
                   seconds=round(time.perf_counter()-first,3),files=files,first_entries=ordered))
