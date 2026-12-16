"""Turn the cleaned energy matrix into search vectors.

Every representation ends the same way: each voxel's gene vector is centred
and scaled to unit length. For such vectors

    inner product = cosine similarity = Pearson correlation,
    squared Euclidean distance = 2 - 2 * correlation,

so ranking by inner product and ranking by Euclidean distance agree. After PCA
the vectors are no longer unit length and Euclidean distance is the only
consistent choice.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .cleaning import CleanIndex
from .ish import IshDataset


@dataclass
class VectorSet:
    """A matrix of search vectors (one row per item) and the metric that goes with it."""

    name: str
    vectors: np.ndarray          # float32, C-contiguous, shape (n, d)
    metric: str                  # "ip" for unit vectors, "l2" for PCA scores
    stamp: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.vectors.shape[0]

    @property
    def d(self) -> int:
        return self.vectors.shape[1]


class Representation(ABC):
    """A way of normalising expression energy before the shared unit-vector step."""

    name: str

    @abstractmethod
    def prepare(self, energy: np.ndarray, missing: np.ndarray) -> np.ndarray:
        """Return genes-by-voxels values with every missing entry filled in.

        `energy` is float32 genes-by-voxels and may be modified in place;
        `missing` marks the entries that carry no measurement.
        """

    def build(self, dataset: IshDataset, clean: CleanIndex) -> np.ndarray:
        """Voxels-by-genes float32 matrix with centred, unit-length rows."""
        block = np.asarray(dataset.expression[clean.experiment_rows])[:, clean.voxel_rows]
        missing = block < 0
        values = self.prepare(block.astype(np.float32, copy=False), missing)

        vectors = np.ascontiguousarray(values.T, dtype=np.float32)
        vectors -= vectors.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.all(norms > 0):
            raise ValueError(f"{int((norms == 0).sum())} voxels have a constant gene vector")
        vectors /= norms
        self.check(vectors)
        return vectors

    @staticmethod
    def check(vectors: np.ndarray, tolerance: float = 1e-3) -> None:
        """Assert the properties every later step relies on."""
        if not np.isfinite(vectors).all():
            raise ValueError("search vectors contain NaN or infinite values")
        if np.abs(np.linalg.norm(vectors, axis=1) - 1.0).max() > tolerance:
            raise ValueError("search vectors are not unit length")
        if np.abs(vectors.mean(axis=1)).max() > tolerance:
            raise ValueError("search vectors are not centred")

    @staticmethod
    def by_name(name: str) -> "Representation":
        try:
            return REPRESENTATIONS[name]()
        except KeyError:
            raise ValueError(f"unknown representation {name!r}; choose from {sorted(REPRESENTATIONS)}") from None


class RawEnergy(Representation):
    """Raw energy with missing entries set to zero.

    This is the Allen Institute's own AGEA metric. It is kept only to compare
    against their official maps; zero-filling is the suspected source of the
    same-plane stripe seen in the proposal.
    """

    name = "raw"

    def prepare(self, energy: np.ndarray, missing: np.ndarray) -> np.ndarray:
        energy[missing] = 0.0
        return energy


class LogZScore(Representation):
    """log1p, then a per-gene z-score across voxels, with missing entries at the gene mean.

    The log tames the heavy right tail of energy. The z-score stops strongly
    expressed genes from dominating and removes the brain-wide correlation
    floor of the raw metric. Missing entries are ignored when the mean and
    standard deviation are computed and then set to 0, the gene's mean on the
    z scale.
    """

    name = "log1p_z"

    def prepare(self, energy: np.ndarray, missing: np.ndarray) -> np.ndarray:
        energy[missing] = 0.0
        np.log1p(energy, out=energy)
        energy[missing] = np.nan
        mean = np.nanmean(energy, axis=1, keepdims=True, dtype=np.float64)
        std = np.nanstd(energy, axis=1, keepdims=True, dtype=np.float64)
        std[std < 1e-9] = 1.0  # a gene with no spatial variation contributes nothing
        energy -= mean.astype(np.float32)
        energy /= std.astype(np.float32)
        energy[missing] = 0.0
        return energy


REPRESENTATIONS: dict[str, type[Representation]] = {
    RawEnergy.name: RawEnergy,
    LogZScore.name: LogZScore,
}


class PcaReducer:
    """PCA fitted once at the largest size; smaller sizes are its leading columns.

    PCA is fitted with an exact solver, so the first k score columns of the
    large fit equal the scores of a k-component fit and a sweep over sizes
    needs only one decomposition.
    """

    def __init__(self, scores: np.ndarray, explained_variance_ratio: np.ndarray, base: VectorSet):
        self.scores = scores
        self.explained_variance_ratio = explained_variance_ratio
        self.base = base

    @classmethod
    def fit(cls, base: VectorSet, max_components: int) -> "PcaReducer":
        from sklearn.decomposition import PCA

        model = PCA(n_components=max_components, svd_solver="covariance_eigh")
        scores = model.fit_transform(base.vectors).astype(np.float32)
        return cls(scores, model.explained_variance_ratio_.astype(np.float64), base)

    @property
    def max_components(self) -> int:
        return self.scores.shape[1]

    def variance_explained(self, n_components: int) -> float:
        """Share of total variance kept by the first `n_components` components."""
        return float(self.explained_variance_ratio[:n_components].sum())

    def reduce(self, n_components: int) -> VectorSet:
        """The first `n_components` PCA scores as a Euclidean vector set."""
        if not 1 <= n_components <= self.max_components:
            raise ValueError(f"n_components must be between 1 and {self.max_components}")
        return VectorSet(
            name=f"{self.base.name}/pca{n_components}",
            vectors=np.ascontiguousarray(self.scores[:, :n_components]),
            metric="l2",
            stamp={"base": self.base.stamp, "pca": n_components, "pca_fit": self.max_components},
        )
