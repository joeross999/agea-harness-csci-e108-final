"""Clustering on a sparse nearest-neighbour graph, and its scoring against labels.

Three steps, each usable on its own:

    graph      every item's k nearest neighbours, found by an index searched
               over all items (`NeighborGraph.from_index`) or taken from stored
               lists (`NeighborGraph.from_lists`). "Flat" as the index gives
               the exact graph, built and timed the same way as any other.
    clusters   Four methods on the same graph:
                 `WardTree`          Ward linkage that may only merge along the
                                     graph's edges; cut at any number of clusters.
                                     The one method that also needs the vectors.
                 `hdbscan_labels`    HDBSCAN on the graph's distances; leaves noise.
                 `ModularityTree`    greedy modularity (Clauset, Newman and Moore);
                                     cut at any number of clusters.
                 `louvain_labels`    Louvain, which optimises the same modularity
                                     and scales to millions of items.
    scores     `ClusterScorer`: how alike the labels inside a cluster are, by
               the Wu-Palmer table of `anatomy`. `agreement` compares two
               clusterings of the same items.

Labels are used for evaluation only; no clustering sees them. Nothing here
depends on the dataset: the same code takes ISH voxels or MERFISH cells.

Reference for Louvain: Blondel, V.D., Guillaume, J.-L., Lambiotte, R. and
Lefebvre, E. (2008). Fast unfolding of communities in large networks.
Journal of Statistical Mechanics, P10008.
"""
from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field

import numpy as np

from .baseline import NeighborLists, drop_self
from .indexes import SearchIndex
from .representation import VectorSet

log = logging.getLogger(__name__)


# ----- the graph ---------------------------------------------------------------


@dataclass
class NeighborGraph:
    """Every item's k nearest neighbours, and the sparse graph they make."""

    ids: np.ndarray               # (n, k) neighbour rows, best first, the item itself excluded; -1 where none was found
    distances: np.ndarray         # (n, k) Euclidean distances to those neighbours
    source: str                   # what found them, e.g. "Flat" or "HNSW16 efSearch=128"
    build_seconds: float = 0.0    # training the index and adding the items
    search_seconds: float = 0.0   # searching every item
    # The two forms the clustering libraries take, each built on first use and kept.
    _matrix: object = field(default=None, init=False, repr=False, compare=False)
    _linked: object = field(default=None, init=False, repr=False, compare=False)

    @property
    def k(self) -> int:
        return self.ids.shape[1]

    def subset(self, rows: np.ndarray) -> "NeighborGraph":
        """The lists of a few items only, to check them against exact answers. Not a graph to cluster."""
        rows = np.asarray(rows)
        return NeighborGraph(self.ids[rows], self.distances[rows], self.source)

    @classmethod
    def from_lists(cls, lists: NeighborLists, k: int, source: str) -> "NeighborGraph":
        """From stored neighbour lists, keeping the first k of each."""
        scores = lists.scores[:, :k].astype(np.float64)
        # On unit vectors the squared distance is 2 - 2 x similarity.
        squared = 2.0 - 2.0 * scores if lists.metric == "ip" else scores
        return cls(lists.ids[:, :k], np.sqrt(np.clip(squared, 0.0, None)).astype(np.float32), source)

    @classmethod
    def from_index(cls, index: SearchIndex, vectors: VectorSet, k: int, search_params: dict | None = None,
                   batch_size: int = 8192) -> "NeighborGraph":
        """Build `index` on the vectors, then search every item for its k nearest neighbours.

        The index must return squared Euclidean distances, as the FAISS indexes
        here do. Each item is asked for k + 1 results and removed from its own.
        """
        search_params = dict(search_params or {})
        name = getattr(index, "factory", type(index).__name__)
        source = " ".join([name] + [f"{setting}={value}" for setting, value in search_params.items()])
        stats = index.build(vectors)
        index.set_search_params(search_params)

        ids = np.empty((vectors.n, k), dtype=np.int32)
        distances = np.empty((vectors.n, k), dtype=np.float32)
        start = reported = time.perf_counter()
        for first in range(0, vectors.n, batch_size):
            rows = np.arange(first, min(first + batch_size, vectors.n))
            squared, found = index.search(vectors.vectors[rows], k + 1)
            found, squared = drop_self(found, squared, rows)
            ids[rows] = found
            distances[rows] = np.sqrt(np.clip(squared, 0.0, None))
            if time.perf_counter() - reported > 30:          # a line now and then on a long search
                reported = time.perf_counter()
                log.info("%s graph: %d of %d items searched", source, rows[-1] + 1, vectors.n)
        search_seconds = time.perf_counter() - start

        missing = int((ids < 0).sum())
        log.info("%s graph: %d items, %d neighbours each; build %.1f s, search %.1f s%s", source, vectors.n, k,
                 stats.train_seconds + stats.add_seconds, search_seconds,
                 f"; {missing:,} neighbours not found" if missing else "")
        return cls(ids, distances, source, stats.train_seconds + stats.add_seconds, search_seconds)

    def sparse(self):
        """Symmetric sparse distance matrix: an edge wherever either item lists the other.

        Built once and shared between the methods, so treat it as read-only.
        """
        if self._matrix is None:
            from scipy.sparse import csr_matrix

            n = len(self.ids)
            rows = np.repeat(np.arange(n), self.k)
            cols = self.ids.ravel()
            found = cols >= 0
            # A sparse matrix reads a stored zero as "no edge", so a zero distance is kept just above zero.
            lengths = np.maximum(self.distances.ravel()[found], 1e-6).astype(np.float64)
            graph = csr_matrix((lengths, (rows[found], cols[found])), shape=(n, n))
            self._matrix = graph.maximum(graph.T)
        return self._matrix

    def as_igraph(self):
        """The same graph for igraph: one undirected edge per linked pair, weighted by similarity. Built once.

        The modularity methods want "larger is closer". On unit vectors the
        correlation of two items is 1 - distance^2 / 2, so the weight is read
        off the stored distance; it is kept just above zero so every edge counts.
        """
        if self._linked is None:
            import igraph
            from scipy.sparse import triu

            pairs = triu(self.sparse(), k=1).tocoo()             # each linked pair once
            self._linked = igraph.Graph(n=len(self.ids), edges=np.column_stack([pairs.row, pairs.col]))
            self._linked.es["weight"] = np.maximum(1.0 - pairs.data ** 2 / 2.0, 1e-6).tolist()
        return self._linked

    def recall(self, reference: "NeighborGraph") -> float:
        """Share of the reference graph's neighbours that this graph also lists.

        Both must hold the same items in the same order. To check a few items,
        take the same `subset` of each.
        """
        if len(self.ids) != len(reference.ids):
            raise ValueError("the two graphs hold different numbers of items; compare the same subset of each")
        # Turn each (row, neighbour) pair into one number. Neighbour ids can exceed the row count in a subset.
        width = int(max(self.ids.max(), reference.ids.max())) + 1
        offset = np.arange(len(self.ids), dtype=np.int64)[:, None] * width
        own = (offset + self.ids)[self.ids >= 0]
        wanted = (offset + reference.ids)[reference.ids >= 0]
        return float(np.isin(wanted, own).mean())


# ----- clusters ----------------------------------------------------------------


class WardTree:
    """Ward linkage over all items, merging only along a graph's edges.

    The tree is fitted once and then cut at any number of clusters, so the
    cuts are nested: each cluster of a finer cut lies inside one cluster of a
    coarser cut. `children[i]` holds the two nodes joined by merge i, which
    creates node `n_items + i`; nodes below `n_items` are the items.
    """

    def __init__(self, children: np.ndarray, n_items: int, seconds: float = 0.0):
        self.children = np.asarray(children)
        self.n_items = n_items
        self.seconds = seconds

    @classmethod
    def fit(cls, vectors: np.ndarray, graph: NeighborGraph) -> "WardTree":
        """Fit the whole tree. Only which items the graph links is used, not the edge lengths."""
        from sklearn.cluster import AgglomerativeClustering

        start = time.perf_counter()
        model = AgglomerativeClustering(n_clusters=2, linkage="ward", connectivity=graph.sparse(),
                                        compute_full_tree=True).fit(vectors)
        seconds = time.perf_counter() - start
        log.info("Ward tree on the %s graph: %d items, %.1f s", graph.source, len(vectors), seconds)
        return cls(model.children_, len(vectors), seconds)

    def cut(self, n_clusters: int) -> np.ndarray:
        """Cluster label of every item after the first `n_items - n_clusters` merges."""
        if not 1 <= n_clusters <= self.n_items:
            raise ValueError(f"n_clusters must be between 1 and {self.n_items}")
        merges = self.n_items - n_clusters
        n_nodes = self.n_items + merges
        parent = list(range(n_nodes))
        for step, (left, right) in enumerate(self.children[:merges].tolist()):
            parent[left] = parent[right] = self.n_items + step

        # A node is numbered above its children, so going down from the top
        # every node meets its parent's label before its own turn.
        labels = [0] * n_nodes
        n_found = 0
        for node in range(n_nodes - 1, -1, -1):
            if parent[node] == node:
                labels[node] = n_found
                n_found += 1
            else:
                labels[node] = labels[parent[node]]
        return np.array(labels[:self.n_items], dtype=np.int64)


def hdbscan_labels(graph: NeighborGraph, min_cluster_size: int = 50, min_samples: int = 10,
                   selection: str = "eom") -> np.ndarray:
    """HDBSCAN on the graph's distances. Items it leaves out as noise are labelled -1.

    `selection` is "eom" (excess of mass, the default) or "leaf". The graph must
    be in one piece and list at least `min_samples` neighbours for every item.
    """
    from sklearn.cluster import HDBSCAN

    model = HDBSCAN(metric="precomputed", min_cluster_size=min_cluster_size, min_samples=min_samples,
                    cluster_selection_method=selection, copy=True)
    return model.fit(graph.sparse()).labels_


class ModularityTree:
    """Greedy modularity on the graph: communities are merged pair by pair, each merge the best for modularity.

    Like the Ward tree it is fitted once and cut at any number of clusters. It
    uses only the graph. `best_count` is the number of clusters at which
    modularity peaks, which is the cut `cut()` makes when no number is given.
    """

    def __init__(self, dendrogram, seconds: float = 0.0):
        self._dendrogram = dendrogram                 # igraph's record of the merges
        self.best_count = dendrogram.optimal_count
        self.seconds = seconds

    @classmethod
    def fit(cls, graph: NeighborGraph) -> "ModularityTree":
        start = time.perf_counter()
        dendrogram = graph.as_igraph().community_fastgreedy(weights="weight")
        seconds = time.perf_counter() - start
        log.info("greedy modularity on the %s graph: %d items, %.1f s", graph.source, len(graph.ids), seconds)
        return cls(dendrogram, seconds)

    def cut(self, n_clusters: int | None = None) -> np.ndarray:
        """Cluster label of every item at `n_clusters`, or at the modularity peak when none is given."""
        return np.array(self._dendrogram.as_clustering(n_clusters).membership, dtype=np.int64)


def louvain_labels(graph: NeighborGraph, resolution: float = 1.0, seed: int = 0) -> np.ndarray:
    """Louvain communities of the graph. Every item is assigned.

    A higher `resolution` gives more and smaller clusters; 1 is plain
    modularity. Items are visited in random order, so the result depends on
    `seed`, which is fixed here to make a run repeatable.
    """
    import igraph

    igraph.set_random_number_generator(random.Random(seed))
    found = graph.as_igraph().community_multilevel(weights="weight", resolution=resolution)
    return np.array(found.membership, dtype=np.int64)


# ----- scores ------------------------------------------------------------------


class ClusterScorer:
    """Scores a clustering against the items' labels, with the rules of the search score.

    `table` is the label-by-label similarity, `codes` each item's row in it,
    and `coarse` marks items whose label is too coarse to score.
    """

    def __init__(self, table: np.ndarray, codes: np.ndarray, coarse: np.ndarray):
        self.table = np.asarray(table)
        self.codes = np.asarray(codes)
        self.coarse = np.asarray(coarse, dtype=bool)

    @classmethod
    def from_scorer(cls, scorer) -> "ClusterScorer":
        """From either project's label scorer: `AnatomyScorer` (ISH) or `CellLabelScorer` (MERFISH)."""
        if hasattr(scorer, "similarity"):       # the ISH scorer keeps its table in a LabelSimilarity
            return cls(scorer.similarity.table, scorer.similarity_codes, scorer.coarse)
        return cls(scorer.table, scorer.codes, scorer.coarse)

    def label_score(self, labels: np.ndarray) -> float:
        """Mean similarity between each item's label and those of the other members of its cluster.

        A cluster-mate with a coarse label counts zero, and an item with a
        coarse label is not scored. Noise items (label -1) are left out, so read
        the score beside the share of items covered.
        """
        labels = np.asarray(labels)
        kept = labels >= 0
        scored = kept & ~self.coarse
        if not scored.any():
            return float("nan")
        sizes = np.bincount(labels[kept])
        clusters, codes = labels[scored], self.codes[scored]
        # Per cluster, how many scored members carry each label; then the summed similarity to each label.
        counts = np.zeros((len(sizes), len(self.table)))
        np.add.at(counts, (clusters, codes), 1)
        totals = counts @ self.table
        own = self.table[codes, codes]                       # an item is not its own cluster-mate
        mates = np.maximum(sizes[clusters] - 1, 1)
        return float(np.mean((totals[clusters, codes] - own) / mates))

    def shuffled_score(self, labels: np.ndarray, seed: int = 0) -> float:
        """The label score with the same cluster sizes and items assigned at random: the chance level."""
        return self.label_score(np.random.default_rng(seed).permutation(np.asarray(labels)))

    def describe(self, labels: np.ndarray) -> dict:
        """One result row: number of clusters, share of items covered, largest cluster's share, label score."""
        labels = np.asarray(labels)
        sizes = np.bincount(labels[labels >= 0])
        return {
            "clusters": len(sizes),
            "covered": float(np.mean(labels >= 0)),
            "largest": float(sizes.max() / len(labels)) if len(sizes) else 0.0,
            "label_score": self.label_score(labels),
        }


def agreement(labels: np.ndarray, reference: np.ndarray) -> float:
    """Share of items that sit in their cluster's best-matching cluster of `reference`.

    Read from the frequency table of the two clusterings: each cluster of
    `labels` is matched to the reference cluster it overlaps most. It is 1 when
    every cluster lies inside one reference cluster, so compare clusterings
    with the same number of clusters. Items that are noise in either are left out.
    """
    labels, reference = np.asarray(labels), np.asarray(reference)
    both = (labels >= 0) & (reference >= 0)
    if not both.any():
        return float("nan")
    table = np.zeros((labels[both].max() + 1, reference[both].max() + 1), dtype=np.int64)
    np.add.at(table, (labels[both], reference[both]), 1)
    return float(table.max(axis=1).sum() / both.sum())
