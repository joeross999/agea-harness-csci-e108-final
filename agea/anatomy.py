"""Score neighbour lists against the atlas labels.

The labels are used for evaluation only; nothing is ever fitted to them.
A neighbour counts as relevant when it shares the query's label at a given
level of the structure tree (or the query's cortical layer). The scores are
the retrieval metrics of `metrics.label_scores`.

A graded score sits beside those: the Wu-Palmer similarity of two labels,
which is 1 for the same structure and falls as their paths in the structure
tree part nearer the root. It needs no choice of level and is kept as one
label-by-label table (`LabelSimilarity`).

Reference: Wu, Z. and Palmer, M. (1994). Verb semantics and lexical selection.
Proceedings of the 32nd Annual Meeting of the ACL, 133-138.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics
from .atlas import Atlas, Ontology
from .cache import CacheEntry
from .cleaning import CleanIndex


def compact_codes(labels: np.ndarray, undefined) -> np.ndarray:
    """Recode arbitrary labels as 0..n, with 0 reserved for `undefined`."""
    unique, codes = np.unique(labels, return_inverse=True)
    codes = codes + 1
    codes[labels == undefined] = 0
    return codes


def wu_palmer_table(paths: np.ndarray) -> np.ndarray:
    """Wu-Palmer similarity between every pair of labels in a tree.

    `paths` has one row per label: its ancestors from the level below the root
    down to the label itself, padded with 0 where the label is shallower. A
    label's depth is the length of its path, and

        similarity = 2 * depth(deepest shared ancestor) / (depth(a) + depth(b))

    This is 1 for the same label and 0 for two labels that share nothing below
    the root. The table is symmetric.
    """
    paths = np.asarray(paths)
    present = paths != 0
    depth = present.sum(axis=1)
    # Two labels share the leading levels on which their paths agree.
    agree = (paths[:, None, :] == paths[None, :, :]) & present[:, None, :]
    shared = np.logical_and.accumulate(agree, axis=2).sum(axis=2)
    total = depth[:, None] + depth[None, :]
    table = np.divide(2.0 * shared, total, out=np.zeros(shared.shape), where=total > 0)
    return table.astype(np.float32)


class LabelSimilarity:
    """Wu-Palmer similarity between atlas labels, kept as one table.

    `table[i, j]` is the similarity of the structures `structure_ids[i]` and
    `structure_ids[j]`, and `depths[i]` is the tree depth of structure i.
    """

    def __init__(self, structure_ids: np.ndarray, depths: np.ndarray, table: np.ndarray):
        self.structure_ids = np.asarray(structure_ids)   # sorted; the row and column order of the table
        self.depths = np.asarray(depths)
        self.table = np.asarray(table)

    @classmethod
    def build(cls, ontology: Ontology, structure_ids: np.ndarray) -> "LabelSimilarity":
        """The table for a set of structure ids, from their paths in the structure tree."""
        structure_ids = np.unique(structure_ids)
        depths = np.array([ontology.depth(int(sid)) for sid in structure_ids])
        levels = range(1, int(depths.max()) + 1)   # level 0 is the root, which every structure shares
        paths = np.array([[ontology.ancestor(int(sid), level) for level in levels] for sid in structure_ids])
        return cls(structure_ids, depths, wu_palmer_table(paths))

    def codes(self, structure_ids: np.ndarray) -> np.ndarray:
        """Row of the table for each structure id."""
        structure_ids = np.asarray(structure_ids)
        codes = np.clip(np.searchsorted(self.structure_ids, structure_ids), 0, len(self.structure_ids) - 1)
        if not np.array_equal(self.structure_ids[codes], structure_ids):
            raise ValueError("a structure id is missing from the label-similarity table")
        return codes

    def save(self, entry: CacheEntry) -> None:
        entry.save_array("structure_ids", self.structure_ids)
        entry.save_array("depths", self.depths)
        entry.save_array("table", self.table)
        entry.commit(n_labels=len(self.structure_ids))

    @classmethod
    def load(cls, entry: CacheEntry) -> "LabelSimilarity":
        return cls(entry.load_array("structure_ids"), entry.load_array("depths"), entry.load_array("table"))


class AnatomyScorer:
    """Label arrays for the cleaned voxels, and scoring of neighbour lists against them."""

    def __init__(self, atlas: Atlas, clean: CleanIndex, depths=(3, 5, 7, 9), min_structure_voxels: int = 30,
                 similarity: LabelSimilarity | None = None, coarse_max_depth: int = 3):
        voxels = atlas.voxels.iloc[clean.voxel_rows]
        structure = voxels["structure_id"].to_numpy()
        self.structure = compact_codes(structure, undefined=0)
        self.min_structure_voxels = min_structure_voxels
        # One label array per level; code 0 means the voxel has no label at that level.
        self.levels: dict[str, np.ndarray] = {
            f"depth {depth}": compact_codes(atlas.ontology.ancestors(structure, depth), undefined=0)
            for depth in depths
        }
        self.levels["isocortex layer"] = compact_codes(voxels["layer"].to_numpy(), undefined="")
        # For the graded score: each voxel's row in the similarity table, and
        # whether its label is too coarse to score.
        self.similarity = similarity
        if similarity is not None:
            self.similarity_codes = similarity.codes(structure)
            self.coarse = voxels["depth"].to_numpy() <= coarse_max_depth

    def graded(self, neighbors: np.ndarray, query_rows: np.ndarray, k: int) -> np.ndarray:
        """Mean Wu-Palmer similarity between each query's label and the labels of its first k neighbours.

        One value per query, between 0 and 1. A neighbour with a coarse label,
        or a missing result (-1), scores zero. A query with a coarse label is
        not scored and gets NaN.
        """
        if self.similarity is None:
            raise ValueError("this scorer was built without a label-similarity table")
        query_rows = np.asarray(query_rows)
        top = np.asarray(neighbors)[:, :k]
        rows = np.clip(top, 0, None)
        values = self.similarity.table[self.similarity_codes[query_rows][:, None], self.similarity_codes[rows]]
        values = np.where((top >= 0) & ~self.coarse[rows], values, 0.0)
        scores = values.mean(axis=1, dtype=float)
        scores[self.coarse[query_rows]] = np.nan
        return scores

    def score(self, neighbors: np.ndarray, query_rows: np.ndarray, k: int) -> pd.DataFrame:
        """Mean scores per level for one set of neighbour lists.

        `neighbors` has one row per entry of `query_rows`. Two averages are
        reported: over queries, and over structures (the mean of each
        structure's own mean, counting only structures with enough voxels),
        so that large structures do not dominate.
        """
        query_rows = np.asarray(query_rows)
        query_structure = self.structure[query_rows]
        structure_size = np.bincount(self.structure)[query_structure]
        rows = []
        for level, labels in self.levels.items():
            scores = metrics.label_scores(neighbors, labels[query_rows], labels, k)
            scored = ~np.isnan(scores["precision"])
            in_large = scored & (structure_size >= self.min_structure_voxels)
            row = {"level": level, "k": k, "n_queries": int(scored.sum())}
            for name, values in scores.items():
                row[name] = float(np.nanmean(values)) if scored.any() else np.nan
                per_structure = pd.Series(values[in_large]).groupby(query_structure[in_large]).mean()
                row[f"{name}_by_structure"] = float(per_structure.mean()) if len(per_structure) else np.nan
            rows.append(row)
        return pd.DataFrame(rows)

    def compare(self, lists: dict[str, np.ndarray], query_rows: np.ndarray, k: int,
                column: str = "precision_capped_by_structure") -> pd.DataFrame:
        """One column per named neighbour list, one row per level, for a single score."""
        table = {name: self.score(ids, query_rows, k).set_index("level")[column] for name, ids in lists.items()}
        return pd.DataFrame(table)
