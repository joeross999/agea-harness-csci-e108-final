"""Stamped on-disk cache.

Each cached artifact is a folder holding arrays, tables and a `meta.json` that
records the settings ("stamp") that produced it. The folder name contains a
hash of the stamp, so artifacts built with different settings can never be
mistaken for one another, and `meta.json` is written last so a half-written
folder is never treated as complete.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import fields, is_dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def jsonable(value):
    """Convert settings (dataclasses, tuples, paths, numpy scalars) to plain JSON types."""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def digest(stamp: dict) -> str:
    """Short, stable hash of a stamp."""
    text = json.dumps(jsonable(stamp), sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:10]


class CacheEntry:
    """One cached artifact: a folder of arrays and tables plus its stamp."""

    META_FILE = "meta.json"

    def __init__(self, folder: Path, stamp: dict):
        self.folder = folder
        self.stamp = jsonable(stamp)

    @property
    def exists(self) -> bool:
        """True once the artifact was fully written with this exact stamp."""
        meta_path = self.folder / self.META_FILE
        if not meta_path.exists():
            return False
        stored = json.loads(meta_path.read_text())["stamp"]
        if stored != self.stamp:
            raise ValueError(f"{self.folder} was built with different settings; delete it to rebuild")
        return True

    def save_array(self, key: str, array: np.ndarray) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        np.save(self.folder / f"{key}.npy", array)

    def load_array(self, key: str, mmap: bool = False) -> np.ndarray:
        return np.load(self.folder / f"{key}.npy", mmap_mode="r" if mmap else None)

    def save_table(self, key: str, table: pd.DataFrame) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        table.to_parquet(self.folder / f"{key}.parquet", index=False)

    def load_table(self, key: str) -> pd.DataFrame:
        return pd.read_parquet(self.folder / f"{key}.parquet")

    def commit(self, **details) -> None:
        """Mark the artifact complete. Call after every array and table is saved."""
        self.folder.mkdir(parents=True, exist_ok=True)
        meta = {
            "stamp": self.stamp,
            "created": datetime.now().isoformat(timespec="seconds"),
            "details": jsonable(details),
        }
        (self.folder / self.META_FILE).write_text(json.dumps(meta, indent=2))

    def details(self) -> dict:
        """Extra facts recorded at commit time (for example a timing record)."""
        return json.loads((self.folder / self.META_FILE).read_text())["details"]


class CacheStore:
    """A folder of cache entries."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def entry(self, name: str, stamp: dict) -> CacheEntry:
        """The entry for `name` built with `stamp`. It may or may not exist yet."""
        return CacheEntry(self.root / f"{name}-{digest(stamp)}", stamp)
