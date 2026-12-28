"""Local asset roots. Nothing is created by importing this module."""
from pathlib import Path
import os

PROJECT = Path(__file__).resolve().parent.parent
BUILD = PROJECT / ".build"


def workspace(name: str, take: str = "") -> Path:
    if not name.isidentifier() or name.startswith("_"):
        raise ValueError("非法构建名")
    target = BUILD / name
    if take:
        if not take.isidentifier() or take.startswith("_") or len(take) > 196:
            raise ValueError("非法试装名")
        target = target / take
    if target.resolve() != target:
        raise ValueError("禁止输出目录重定向")
    return target


ROOT = (workspace(os.environ.get("MODELGEN_PROFILE", "default")) / "cache").as_posix()
