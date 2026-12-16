"""The fixed set of query voxels every timing and per-query metric uses.

One thousand queries follows the course's similarity-search assignment. The
set is a uniform random sample of the cleaned voxels plus a few named seeds
that appear in figures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .atlas import Atlas
from .cleaning import CleanIndex
from .config import Config, NamedSeed


class QuerySet:
    """A table of query voxels; `rows` gives their clean rows."""

    def __init__(self, table: pd.DataFrame):
        self.table = table

    @property
    def rows(self) -> np.ndarray:
        return self.table["clean_row"].to_numpy()

    def __len__(self) -> int:
        return len(self.table)

    def named(self) -> pd.DataFrame:
        """The named seeds only."""
        return self.table[self.table["named"] != ""]

    @classmethod
    def build(cls, atlas: Atlas, clean: CleanIndex, config: Config) -> "QuerySet":
        rng = np.random.default_rng(config.query_seed)
        voxels = atlas.voxels.iloc[clean.voxel_rows].reset_index(drop=True)

        named_rows = [cls._locate(seed, atlas, clean, voxels, rng) for seed in config.named_seeds]
        pool = np.setdiff1d(np.arange(clean.n_voxels), named_rows)
        n_random = config.n_queries - len(named_rows)
        random_rows = rng.choice(pool, size=n_random, replace=False)

        clean_rows = np.concatenate([named_rows, random_rows]).astype(np.int64)
        table = voxels.iloc[clean_rows].reset_index(drop=True)
        table.insert(0, "clean_row", clean_rows)
        table.insert(1, "brain_row", clean.brain_row_of(clean_rows))
        table["named"] = [seed.acronym for seed in config.named_seeds] + [""] * n_random
        return cls(table)

    @staticmethod
    def _locate(seed: NamedSeed, atlas: Atlas, clean: CleanIndex, voxels: pd.DataFrame,
                rng: np.random.Generator) -> int:
        """Clean row of a named seed.

        A pinned coordinate is used when it survives cleaning. Otherwise an
        interior voxel of the structure in the left hemisphere is drawn, which
        keeps the seed away from structure borders and from the midline.
        """
        if seed.xyz is not None:
            brain_row = atlas.brain_row_of(*seed.xyz)
            clean_row = int(clean.clean_row_of([brain_row])[0]) if brain_row >= 0 else -1
            if clean_row >= 0:
                return clean_row
            print(f"named seed {seed.acronym} at {seed.xyz} is not in the cleaned data; drawing another voxel")

        in_structure = (voxels["acronym"] == seed.acronym).to_numpy()
        left = (voxels["hemisphere"] == "L").to_numpy()
        interior = voxels["interior"].to_numpy()
        for candidates in (in_structure & left & interior, in_structure & left, in_structure):
            if candidates.any():
                return int(rng.choice(np.flatnonzero(candidates)))
        raise ValueError(f"no cleaned voxel is labelled {seed.acronym}")
