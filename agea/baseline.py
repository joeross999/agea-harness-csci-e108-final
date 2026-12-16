"""Exact (flat) search and the reference answers every index is scored against.

Two exact answers are kept apart on purpose:
    truth       exact inner product on the unit vectors in full gene space.
                These are the real AGEA neighbours.
    reference   exact Euclidean search inside one PCA space. This is the best
                any index built on that embedding could do.
The gap between them is the cost of the projection; the gap between an index
and the reference is the cost of the index.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cache import CacheEntry
from .representation import VectorSet
from .timing import QueryTimer


def drop_self(ids: np.ndarray, scores: np.ndarray, own_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove each query's own id from its result row.

    `ids` and `scores` hold one more column than wanted. The query is removed
    by id, not by position, because ties or an approximate index can put it
    anywhere or leave it out. Rows that do not contain the query lose their
    last column instead.
    """
    is_self = ids == np.asarray(own_ids)[:, None]
    is_self[~is_self.any(axis=1), -1] = True
    # Guard against an id appearing twice in a row: remove only its first occurrence.
    first = is_self.argmax(axis=1)
    keep = np.ones(ids.shape, dtype=bool)
    keep[np.arange(len(ids)), first] = False
    width = ids.shape[1] - 1
    return ids[keep].reshape(len(ids), width), scores[keep].reshape(len(ids), width)


@dataclass
class NeighborLists:
    """Neighbours of a set of query rows, best first, the query itself excluded.

    `scores` are similarities when `metric` is "ip" and squared Euclidean
    distances when it is "l2".
    """

    ids: np.ndarray
    scores: np.ndarray
    metric: str

    @property
    def depth(self) -> int:
        return self.ids.shape[1]

    def subset(self, rows: np.ndarray) -> "NeighborLists":
        return NeighborLists(self.ids[rows], self.scores[rows], self.metric)


class ExactSearch:
    """Exhaustive search over a vector set: compares the query with every row."""

    def __init__(self, vectors: VectorSet):
        import faiss

        index_class = faiss.IndexFlatIP if vectors.metric == "ip" else faiss.IndexFlatL2
        self._index = index_class(vectors.d)
        self._index.add(vectors.vectors)
        self.vectors = vectors

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Scores and ids of the k best rows for each query vector."""
        return self._index.search(np.ascontiguousarray(queries, dtype=np.float32), k)

    def neighbors(self, rows: np.ndarray, depth: int, batch_size: int = 2048) -> NeighborLists:
        """The `depth` nearest rows to each of `rows`, the row itself excluded."""
        rows = np.asarray(rows)
        ids = np.empty((len(rows), depth), dtype=np.int32)
        scores = np.empty((len(rows), depth), dtype=np.float32)
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            batch_scores, batch_ids = self.search(self.vectors.vectors[batch], depth + 1)
            batch_ids, batch_scores = drop_self(batch_ids, batch_scores, batch)
            ids[start:start + len(batch)] = batch_ids
            scores[start:start + len(batch)] = batch_scores
        return NeighborLists(ids, scores, self.vectors.metric)


@dataclass
class ExactBaseline:
    """The cached truth for one vector set."""

    neighbors: NeighborLists            # every row's exact neighbours
    query_rows: np.ndarray              # the fixed query set
    query_similarity: np.ndarray        # similarity of each query to every row (the AGEA map)
    timing: dict                        # flat-search timing recorded at build time

    def for_queries(self) -> NeighborLists:
        """Exact neighbours of the query set only."""
        return self.neighbors.subset(self.query_rows)

    @classmethod
    def compute(cls, vectors: VectorSet, query_rows: np.ndarray, depth: int, timer: QueryTimer,
                timing_k: int) -> "ExactBaseline":
        if vectors.metric != "ip":
            raise ValueError("the truth baseline is defined on unit vectors with inner product")
        search = ExactSearch(vectors)
        neighbors = search.neighbors(np.arange(vectors.n), depth)

        queries = vectors.vectors[query_rows]
        similarity = np.clip(queries @ vectors.vectors.T, -1.0, 1.0).astype(np.float32)
        timing = timer.measure(search.search, queries, timing_k + 1).as_dict()
        return cls(neighbors, np.asarray(query_rows), similarity, timing)

    def save(self, entry: CacheEntry) -> None:
        entry.save_array("neighbor_ids", self.neighbors.ids)
        entry.save_array("neighbor_scores", self.neighbors.scores)
        entry.save_array("query_rows", self.query_rows)
        entry.save_array("query_similarity", self.query_similarity)
        entry.commit(timing=self.timing, depth=self.neighbors.depth)

    @classmethod
    def load(cls, entry: CacheEntry) -> "ExactBaseline":
        neighbors = NeighborLists(entry.load_array("neighbor_ids"), entry.load_array("neighbor_scores"), "ip")
        return cls(
            neighbors=neighbors,
            query_rows=entry.load_array("query_rows"),
            query_similarity=entry.load_array("query_similarity"),
            timing=entry.details()["timing"],
        )


def spatial_neighbors(coordinates_mm: np.ndarray, depth: int, leaf_size: int = 40) -> NeighborLists:
    """The `depth` physically nearest voxels to every voxel, found with a KD-tree.

    This is the baseline for anatomy scores: neighbours chosen by position
    alone. Three dimensions is where a KD-tree is exact and fast.
    """
    from sklearn.neighbors import KDTree

    tree = KDTree(coordinates_mm, leaf_size=leaf_size)
    distances, ids = tree.query(coordinates_mm, k=depth + 1)
    ids, distances = drop_self(ids, distances, np.arange(len(coordinates_mm)))
    return NeighborLists(ids.astype(np.int32), (distances ** 2).astype(np.float32), "l2")


def random_neighbors(n: int, depth: int, seed: int) -> np.ndarray:
    """`depth` uniformly random row ids for each of n rows: the chance baseline."""
    return np.random.default_rng(seed).integers(0, n, size=(n, depth), dtype=np.int32)
