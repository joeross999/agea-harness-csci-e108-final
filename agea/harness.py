"""Benchmark harness: build an index, measure it, score it against the exact answers.

One call to `Benchmark.run` produces one row per query-time setting, holding
the three things the course asks to be traded off (accuracy, memory, speed):

    accuracy   recall@k, nDCG and reciprocal rank against the truth, and
               recall@k against the embedding's own exact search when the
               index lives in a PCA space
    anatomy    Wu-Palmer similarity between the query's atlas label and the
               labels of the voxels returned, when a label scorer is given;
               further label scores, when given, get their own columns
    memory     size of the written index
    speed      build time, batch time for the whole query set, single-query latency

Each row also records the number of queries and the search depth behind its
timings. Rows go to a `ResultsTable` on disk, and report figures are drawn
from that table rather than from live runs.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .baseline import ExactBaseline, NeighborLists, drop_self
from .indexes import FaissIndex, KDTreeIndex, SearchIndex
from .queries import QuerySet
from .representation import VectorSet
from .timing import QueryTimer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexSpec:
    """One index configuration and the query-time settings to sweep.

    family        "flat", "tree", "hash", "quantization", "graph" or "composite"
    factory       FAISS index-factory string (ignored when kind is "kdtree")
    build_params  settings fixed at build time, for example {"efConstruction": 200}
    search_grid   one dict per query-time setting, for example ({"nprobe": 1}, {"nprobe": 16})
    """

    label: str
    family: str
    factory: str = ""
    build_params: dict = field(default_factory=dict)
    search_grid: tuple[dict, ...] = ({},)
    kind: str = "faiss"

    def make(self) -> SearchIndex:
        if self.kind == "faiss":
            return FaissIndex(self.factory, self.build_params)
        if self.kind == "kdtree":
            return KDTreeIndex(**self.build_params)
        raise ValueError(f"unknown index kind {self.kind!r}")


class ResultsTable:
    """Benchmark results on disk, one row per (database, index, settings)."""

    KEY = ["database", "label", "factory", "build_params", "search_params"]

    def __init__(self, path: Path):
        self.path = Path(path)
        self.frame = pd.read_csv(self.path) if self.path.exists() else pd.DataFrame()

    def add(self, rows: pd.DataFrame) -> None:
        """Append rows; a re-run of the same configuration replaces its old rows."""
        combined = pd.concat([self.frame, rows], ignore_index=True)
        # Key columns are text; an empty one reads back from CSV as missing.
        for column in self.KEY:
            values = combined[column].astype(object)
            combined[column] = values.where(values.notna(), "").astype(str)
        self.frame = combined.drop_duplicates(self.KEY, keep="last").reset_index(drop=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.frame.to_csv(self.path, index=False)


class Benchmark:
    """Runs index specifications against one database and one set of exact answers.

    Every search fetches `depth` neighbours per query, where `depth` is the
    largest k, and each recall@k is read off the front of that one list, as
    the course notebook does. Timings are therefore for a search of that depth.

    `label_scorer` is optional: any object with a `graded(neighbors, query_rows, k)`
    method that returns one label-similarity score per query, such as
    `anatomy.AnatomyScorer`. Its columns are `wu_palmer@k`.

    `extra_label_scorers` is optional too: a dict of name to scorer of the same
    kind, each scored into its own columns, `wu_palmer_<name>@k`. MERFISH uses it
    for cell type (`wu_palmer_cell_type@k`); ISH passes none, so its rows are unchanged.
    """

    def __init__(self, vectors: VectorSet, queries: QuerySet, truth: ExactBaseline,
                 reference: NeighborLists | None, k_values: tuple[int, ...],
                 timer: QueryTimer, results: ResultsTable | None = None, label_scorer=None,
                 extra_label_scorers: dict | None = None):
        self.vectors = vectors
        self.query_rows = queries.rows
        self.query_vectors = np.ascontiguousarray(vectors.vectors[self.query_rows])
        self.truth = truth
        self.truth_ids = truth.for_queries().ids
        self.truth_scores = truth.for_queries().scores
        self.reference = reference
        self.k_values = tuple(k_values)
        self.depth = max(k_values)
        self.timer = timer
        self.results = results
        self.label_scorer = label_scorer
        self.extra_label_scorers = dict(extra_label_scorers or {})

    def search(self, index: SearchIndex) -> np.ndarray:
        """The index's neighbours of every query, the query itself removed."""
        distances, ids = index.search(self.query_vectors, self.depth + 1)
        ids, _ = drop_self(ids, distances, self.query_rows)
        return ids

    def run(self, spec: IndexSpec) -> pd.DataFrame:
        """Build and measure one specification; return and store its result rows."""
        log.info("%s on %s: building %s", spec.label, self.vectors.name, spec.factory or spec.kind)
        index = spec.make()
        build = index.build(self.vectors)
        memory = index.memory_bytes()
        log.info("%s: built (train %.1f s, add %.1f s, %.1f MB)",
                 spec.label, build.train_seconds, build.add_seconds, memory / 1e6)

        headline = f"recall@{10 if 10 in self.k_values else self.depth}"  # the one score shown in progress lines
        rows = []
        for number, params in enumerate(spec.search_grid, start=1):
            index.set_search_params(params)
            timing = self.timer.measure(index.search, self.query_vectors, self.depth + 1)
            row = {
                "database": self.vectors.name,
                "label": spec.label,
                "family": spec.family,
                "factory": spec.factory,
                "build_params": json.dumps(spec.build_params, sort_keys=True),
                "search_params": json.dumps(params, sort_keys=True),
                "n": self.vectors.n,
                "d": self.vectors.d,
                "train_seconds": build.train_seconds,
                "add_seconds": build.add_seconds,
                "memory_mb": memory / 1e6,
                "bytes_per_vector": memory / self.vectors.n,
                # The batch time as measured, and the same time scaled to 1,000 queries for display.
                "n_queries": timing.n_queries,
                "search_depth": self.depth,
                "batch_seconds": timing.batch_seconds,
                "seconds_per_1000_queries": timing.seconds_per_1000_queries,
                "latency_ms_median": timing.latency_ms_median,
                "latency_ms_p95": timing.latency_ms_p95,
                "latency_ms_mean": timing.latency_ms_mean,
                "latency_ms_std": timing.latency_ms_std,
                "threads": timing.threads,
                "measured": datetime.now().isoformat(timespec="seconds"),
            }
            row.update(self.score(self.search(index)))
            rows.append(row)
            log.info("%s %s (%d of %d): %.3g s per 1,000 queries, %s %.3f",
                     spec.label, row["search_params"], number, len(spec.search_grid),
                     timing.seconds_per_1000_queries, headline, row[headline])

        frame = pd.DataFrame(rows)
        if self.results is not None:
            self.results.add(frame)
        return frame

    def score(self, returned: np.ndarray) -> dict[str, float]:
        """Mean of every accuracy metric over the query set for one set of returned lists."""
        scores: dict[str, float] = {}
        for k in self.k_values:
            scores[f"recall@{k}"] = float(metrics.recall_at_k(returned, self.truth_ids, k).mean())
            if self.reference is not None:
                scores[f"reference_recall@{k}"] = float(
                    metrics.recall_at_k(returned, self.reference.ids, k).mean())

        # Graded accuracy: how much true similarity the returned lists hold. It needs a full
        # similarity row per query; a truth kept for the queries only (MERFISH) has none.
        if self.truth.query_similarity is not None:
            gain = metrics.gains(self.truth.query_similarity, returned)
            for k in (10, self.depth):
                scores[f"ndcg@{k}"] = float(np.nanmean(metrics.ndcg_at_k(gain, self.truth_scores, k)))
        scores["mrr"] = float(metrics.reciprocal_rank(returned, self.truth_ids[:, 0]).mean())

        # Graded anatomy: how close the returned voxels' atlas labels are to the query's own.
        # Queries the scorer does not score come back as NaN and are left out of the mean.
        if self.label_scorer is not None:
            for k in (10, self.depth):
                graded = self.label_scorer.graded(returned, self.query_rows, k)
                scores[f"wu_palmer@{k}"] = float(np.nanmean(graded))

        # Further label scores, each in its own columns (for MERFISH, cell type).
        for name, scorer in self.extra_label_scorers.items():
            for k in (10, self.depth):
                graded = scorer.graded(returned, self.query_rows, k)
                scores[f"wu_palmer_{name}@{k}"] = float(np.nanmean(graded))
        return scores
