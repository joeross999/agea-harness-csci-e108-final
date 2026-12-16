"""Search indexes behind one small interface.

The harness only needs four things from an index: build it, set its search
settings, search it and report its size. `FaissIndex` covers every FAISS index
that can be written as an index-factory string (the way the course builds
composite indexes). `KDTreeIndex` wraps scikit-learn's KD-tree.

Indexes are always built with Euclidean distance. For unit vectors that gives
the same ranking as inner product, and it is the metric product-quantized
codes are designed for.
"""
from __future__ import annotations

import os
import pickle
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .representation import VectorSet


@dataclass(frozen=True)
class BuildStats:
    train_seconds: float
    add_seconds: float


class SearchIndex(ABC):
    """What the benchmark harness needs from any index."""

    @abstractmethod
    def build(self, vectors: VectorSet) -> BuildStats:
        """Train the index if it needs training, then add every vector."""

    @abstractmethod
    def set_search_params(self, params: dict) -> None:
        """Apply query-time settings such as nprobe or efSearch."""

    @abstractmethod
    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Distances and ids of the k nearest rows for each query; ids are -1 when fewer are found."""

    @abstractmethod
    def memory_bytes(self) -> int:
        """Size of the index when written out, counting only what search uses."""


class FaissIndex(SearchIndex):
    """A FAISS index described by an index-factory string.

    Examples: "Flat", "HNSW32", "IVF256,PQ16", "PCA64,IVF256,PQ16",
    "OPQ16,IVF256,PQ16,RFlat". Query-time settings are applied by name
    through FAISS's parameter space: "nprobe" (IVF), "efSearch" (HNSW) and
    "k_factor_rf" (the candidate multiplier of an RFlat refinement stage).
    The one build-time setting supported is "efConstruction" (HNSW).
    """

    def __init__(self, factory: str, build_params: dict | None = None):
        self.factory = factory
        self.build_params = dict(build_params or {})
        self._index = None

    def build(self, vectors: VectorSet) -> BuildStats:
        import faiss

        self._index = faiss.index_factory(vectors.d, self.factory, faiss.METRIC_L2)
        for name, value in self.build_params.items():
            if name != "efConstruction":
                raise ValueError(f"unsupported build setting {name!r}")
            self._hnsw_of(self._index).efConstruction = int(value)

        start = time.perf_counter()
        self._index.train(vectors.vectors)
        trained = time.perf_counter()
        self._index.add(vectors.vectors)
        added = time.perf_counter()
        return BuildStats(train_seconds=trained - start, add_seconds=added - trained)

    @staticmethod
    def _hnsw_of(index):
        """Find the HNSW graph inside an index, looking through wrappers."""
        import faiss

        index = faiss.downcast_index(index)
        if hasattr(index, "hnsw"):
            return index.hnsw
        for inner in ("index", "base_index", "quantizer"):  # pre-transform, refine, IVF
            if hasattr(index, inner):
                return FaissIndex._hnsw_of(getattr(index, inner))
        raise ValueError("this index has no HNSW graph to configure")

    def set_search_params(self, params: dict) -> None:
        import faiss

        space = faiss.ParameterSpace()
        for name, value in params.items():
            space.set_index_parameter(self._index, name, float(value))

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        return self._index.search(np.ascontiguousarray(queries, dtype=np.float32), k)

    def memory_bytes(self) -> int:
        """Write the index to a temporary file and read the file size.

        FAISS is C++ behind a Python interface, so Python cannot see the
        index's memory directly. This is the method the course notebook uses.
        One part of the file is not counted: the matrix a PCA transform keeps
        from its training, which search never reads (D79).
        """
        import faiss

        handle, path = tempfile.mkstemp(suffix=".faiss")
        os.close(handle)
        try:
            faiss.write_index(self._index, path)
            return os.path.getsize(path) - self._pca_training_bytes(self._index)
        finally:
            os.remove(path)

    @staticmethod
    def _pca_training_bytes(index) -> int:
        """Bytes of the full PCA matrix that FAISS writes with a PCA index; 0 for any other index.

        A PCA transform applies only its projection (`A`: kept dimensions by
        input dimensions). The full matrix (`PCAMat`: input dimensions squared)
        is left over from training. Its size is read from the index, not assumed.
        """
        import faiss

        index = faiss.downcast_index(index)
        if hasattr(index, "base_index"):  # a refine stage wraps the index that holds the transform
            return FaissIndex._pca_training_bytes(index.base_index)
        if not hasattr(index, "chain"):  # no transform in front of the index
            return 0
        transforms = (faiss.downcast_VectorTransform(index.chain.at(i)) for i in range(index.chain.size()))
        return sum(4 * t.PCAMat.size() for t in transforms if isinstance(t, faiss.PCAMatrix))  # float32


class KDTreeIndex(SearchIndex):
    """Exact search with a KD-tree. Only sensible in low dimensions (about 20 or fewer)."""

    def __init__(self, leaf_size: int = 40):
        self.leaf_size = leaf_size
        self._tree = None

    def build(self, vectors: VectorSet) -> BuildStats:
        from sklearn.neighbors import KDTree

        start = time.perf_counter()
        self._tree = KDTree(vectors.vectors, leaf_size=self.leaf_size)
        return BuildStats(train_seconds=0.0, add_seconds=time.perf_counter() - start)

    def set_search_params(self, params: dict) -> None:
        if params:
            raise ValueError("a KD-tree has no query-time settings")

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        distances, ids = self._tree.query(queries, k=k)
        return distances ** 2, ids

    def memory_bytes(self) -> int:
        return len(pickle.dumps(self._tree))
