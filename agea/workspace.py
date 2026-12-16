"""One entry point for the ISH side of the project.

`IshWorkspace` wires the layers together. Each artifact is built the first
time it is asked for, written to the cache with the settings that produced
it, and loaded from the cache afterwards:

    workspace = IshWorkspace()
    workspace.clean.attrition            # what cleaning removed
    vectors = workspace.vectors          # unit vectors, one row per cleaned voxel
    truth = workspace.truth              # exact neighbours of every voxel
    bench = workspace.benchmark(64)      # harness on the 64-component PCA space
    bench.run(IndexSpec("HNSW32", "graph", "HNSW32", search_grid=({"efSearch": 64},)))

Call `agea.show_progress()` first to see a line for each cached step, saying
whether it was loaded or is being built.
"""
from __future__ import annotations

import logging
from functools import cached_property

import numpy as np

from .anatomy import AnatomyScorer, LabelSimilarity
from .atlas import Atlas
from .baseline import ExactBaseline, ExactSearch, NeighborLists, random_neighbors, spatial_neighbors
from .cache import CacheEntry, CacheStore, digest
from .cleaning import CleanIndex, Cleaner
from .config import Config
from .harness import Benchmark, ResultsTable
from .ish import IshDataset
from .queries import QuerySet
from .representation import PcaReducer, Representation, VectorSet
from .timing import QueryTimer

log = logging.getLogger(__name__)


class IshWorkspace:
    """Lazily built, cached access to every ISH artifact."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.store = CacheStore(self.config.cache_dir / "ish")
        self.timer = QueryTimer(self.config.timing_threads, self.config.timing_repeats)

    def _entry(self, name: str, stamp: dict) -> CacheEntry:
        """The cache entry for one step, with a progress line saying whether it is loaded or built."""
        entry = self.store.entry(name, stamp)
        status = "loading from cache" if entry.exists else "not cached, building now"
        log.info("%s: %s (%s)", name, status, entry.folder.name)
        return entry

    # ----- raw data ---------------------------------------------------------

    @cached_property
    def atlas(self) -> Atlas:
        return Atlas.load(self.config)

    @cached_property
    def dataset(self) -> IshDataset:
        return IshDataset.load(self.config, self.atlas)

    # ----- cleaning ---------------------------------------------------------

    @cached_property
    def _clean_stamp(self) -> dict:
        return {"raw_shape": list(self.dataset.expression.shape), "rules": self.config.cleaning}

    @cached_property
    def clean(self) -> CleanIndex:
        entry = self._entry("clean", self._clean_stamp)
        if not entry.exists:
            Cleaner(self.dataset, self.config.cleaning).run().save(entry)
        return CleanIndex.load(entry)

    # ----- search vectors ---------------------------------------------------

    def _vectors_stamp(self, representation: str) -> dict:
        """The stamp of a vector set, built from settings alone.

        Naming a cache entry or a results file must not load the matrix, so
        every stamp that refers to the vectors uses this, not `self.vectors.stamp`.
        """
        return {"clean": digest(self._clean_stamp), "representation": representation}

    def build_vectors(self, representation: str, cache: bool = True) -> VectorSet:
        """Unit vectors for one representation, one row per cleaned voxel."""
        stamp = self._vectors_stamp(representation)
        entry = self._entry("vectors", stamp)
        if entry.exists:
            matrix = entry.load_array("vectors")
        else:
            matrix = Representation.by_name(representation).build(self.dataset, self.clean)
            if cache:
                entry.save_array("vectors", matrix)
                entry.commit(shape=list(matrix.shape))
        return VectorSet(representation, matrix, "ip", stamp)

    @cached_property
    def vectors(self) -> VectorSet:
        """The working representation named in the config."""
        return self.build_vectors(self.config.representation)

    @cached_property
    def pca(self) -> PcaReducer:
        stamp = {
            "vectors": digest(self._vectors_stamp(self.config.representation)),
            "components": self.config.pca_max_components,
        }
        entry = self._entry("pca", stamp)
        if not entry.exists:
            reducer = PcaReducer.fit(self.vectors, self.config.pca_max_components)
            entry.save_array("scores", reducer.scores)
            entry.save_array("explained_variance_ratio", reducer.explained_variance_ratio)
            entry.commit()
        return PcaReducer(entry.load_array("scores"), entry.load_array("explained_variance_ratio"), self.vectors)

    # ----- queries and exact answers ----------------------------------------

    @cached_property
    def _query_stamp(self) -> dict:
        return {
            "clean": digest(self._clean_stamp),
            "n_queries": self.config.n_queries,
            "seed": self.config.query_seed,
            "named_seeds": self.config.named_seeds,
        }

    @cached_property
    def queries(self) -> QuerySet:
        entry = self._entry("queries", self._query_stamp)
        if not entry.exists:
            entry.save_table("queries", QuerySet.build(self.atlas, self.clean, self.config).table)
            entry.commit()
        return QuerySet(entry.load_table("queries"))

    @cached_property
    def truth(self) -> ExactBaseline:
        """Exact neighbours in full gene space: the answers every method is scored against."""
        stamp = {
            "vectors": digest(self._vectors_stamp(self.config.representation)),
            "queries": digest(self._query_stamp),
            "depth": self.config.baseline_depth,
        }
        entry = self._entry("truth", stamp)
        if not entry.exists:
            ExactBaseline.compute(
                self.vectors, self.queries.rows, self.config.baseline_depth, self.timer,
                timing_k=max(self.config.k_values),
            ).save(entry)
        return ExactBaseline.load(entry)

    def reference(self, n_components: int) -> NeighborLists:
        """Exact Euclidean neighbours of the queries inside one PCA space."""
        depth = max(self.config.k_values)
        stamp = {"pca": self.pca.reduce(n_components).stamp, "queries": digest(self._query_stamp), "depth": depth}
        entry = self._entry("reference", stamp)
        if not entry.exists:
            lists = ExactSearch(self.pca.reduce(n_components)).neighbors(self.queries.rows, depth)
            entry.save_array("ids", lists.ids)
            entry.save_array("scores", lists.scores)
            entry.commit()
        return NeighborLists(entry.load_array("ids"), entry.load_array("scores"), "l2")

    # ----- anatomy baselines ------------------------------------------------

    @cached_property
    def spatial(self) -> NeighborLists:
        """Each cleaned voxel's physically nearest cleaned voxels."""
        stamp = {"clean": digest(self._clean_stamp), "depth": self.config.spatial_depth}
        entry = self._entry("spatial", stamp)
        if not entry.exists:
            voxels = self.atlas.voxels.iloc[self.clean.voxel_rows]
            coordinates = voxels[["x_mm", "y_mm", "z_mm"]].to_numpy()
            lists = spatial_neighbors(coordinates, self.config.spatial_depth)
            entry.save_array("ids", lists.ids)
            entry.save_array("scores", lists.scores)
            entry.commit()
        return NeighborLists(entry.load_array("ids"), entry.load_array("scores"), "l2")

    @cached_property
    def random(self) -> np.ndarray:
        """Random neighbour ids for every cleaned voxel: the chance level."""
        return random_neighbors(self.clean.n_voxels, self.config.spatial_depth, self.config.query_seed)

    @cached_property
    def label_similarity(self) -> LabelSimilarity:
        """Wu-Palmer similarity between every pair of atlas labels found in the brain."""
        structure_ids = np.unique(self.atlas.voxels["structure_id"].to_numpy())
        stamp = {"measure": "wu_palmer", "structures": digest({"ids": structure_ids.tolist()})}
        entry = self._entry("label_similarity", stamp)
        if not entry.exists:
            LabelSimilarity.build(self.atlas.ontology, structure_ids).save(entry)
        return LabelSimilarity.load(entry)

    @cached_property
    def anatomy(self) -> AnatomyScorer:
        # The graded score treats a label as coarse at the same depth the cleaning rules do.
        return AnatomyScorer(self.atlas, self.clean, self.config.anatomy_depths, self.config.min_structure_voxels,
                             self.label_similarity, self.config.cleaning.uninformative_max_depth)

    # ----- benchmarking -----------------------------------------------------

    @cached_property
    def results(self) -> ResultsTable:
        return ResultsTable(self.store.root / f"results-{digest(self.truth_stamp)}.csv")

    @property
    def truth_stamp(self) -> dict:
        return {
            "vectors": self._vectors_stamp(self.config.representation),
            "queries": self._query_stamp,
            "depth": self.config.baseline_depth,
        }

    def benchmark(self, n_components: int | None = None) -> Benchmark:
        """A harness over the unit vectors, or over a PCA space when `n_components` is given."""
        if n_components is None:
            vectors, reference = self.vectors, None
        else:
            vectors, reference = self.pca.reduce(n_components), self.reference(n_components)
        return Benchmark(
            vectors, self.queries, self.truth, reference,
            self.config.k_values, self.timer, self.results, self.anatomy,
        )
