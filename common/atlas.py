"""Local two-plane expression atlas. Build off to the side, verify, publish once."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from PIL import Image

CHANNELS = ("face", "glow")


def verify_tiles(folder: Path, start: int, count: int):
    for tile in range(start, start+count):
        for channel in CHANNELS:
            path = folder / f"{channel}.{tile}.png"
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"缺少图块：{channel}.{tile}")
            with Image.open(path) as im:
                if im.format != "PNG" or min(im.size) < 1:
                    raise ValueError(f"损坏图块：{channel}.{tile}")
                im.verify()


def bake(artist, states, pixels, start, initial, job_options=None):
    """The supplied artist owns its state representation, base texture and mouth policy."""
    if not states or pixels<1 or start<1001:
        raise ValueError("无效图集参数")
    options = dict(job_options or {})
    identity = ([artist.signature(s) for s in states], artist.version(), pixels, start, sorted(options.items()))
    key = sha256(repr(identity).encode()).hexdigest()[:20]
    root = Path(artist.TEX) / "expressions"
    folder = root / key
    if folder.exists():
        verify_tiles(folder,start,len(states))
        return folder.as_posix()
    root.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".bake-",dir=root) as work:
        tmp = Path(work)/"tiles"
        tmp.mkdir()
        for channel, source in zip(CHANNELS, initial(), strict=True):
            shutil.copyfile(source,tmp/f"{channel}.{start}.png")
        for i,state in enumerate(states[1:],start+1):
            paths = [str(tmp/f"{channel}.{i}.png") for channel in CHANNELS]
            artist.bake_one(artist.Job(state,pixels,None,*paths,**options))
        verify_tiles(tmp,start,len(states))
        try:
            tmp.rename(folder)
        except OSError:
            if not folder.is_dir():
                raise
            verify_tiles(folder,start,len(states))
    return folder.as_posix()
