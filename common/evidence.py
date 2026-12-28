"""Machine evidence for builds. Character definitions are never deserialized."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path: Path, data):
    encoded = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w",dir=path.parent,delete=False,encoding="utf-8") as f:
        f.write(encoded)
    os.replace(f.name,path)
