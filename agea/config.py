"""Project-wide settings.

Every number that used to be hard-coded in the exploration notebooks lives here:
grid geometry, cleaning thresholds, the neighbour counts used for evaluation,
random seeds and the server addresses. Nothing in this module does any work.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class GridSpec:
    """Geometry of the Allen 200 micron expression grid.

    Axes are PIR: x runs anterior to posterior, y superior to inferior and
    z left to right. Grid point i sits at i * voxel_mm, so a coordinate in mm
    maps to a grid index by rounding, never by flooring.
    """

    dims: tuple[int, int, int] = (67, 41, 58)
    voxel_mm: float = 0.2
    midline_mm: float = 5.7

    @property
    def n_points(self) -> int:
        """Number of points in the full grid, brain or not."""
        return int(np.prod(self.dims))

    @property
    def volume_shape(self) -> tuple[int, int, int]:
        """Shape of a flat grid array reshaped into a volume: (z, y, x)."""
        return self.dims[::-1]

    def flat_to_xyz(self, flat):
        """Split flat grid indices into (x, y, z) grid coordinates."""
        flat = np.asarray(flat)
        nx, ny, _ = self.dims
        return flat % nx, (flat // nx) % ny, flat // (nx * ny)

    def xyz_to_flat(self, x, y, z):
        """Combine (x, y, z) grid coordinates into flat grid indices."""
        nx, ny, _ = self.dims
        return np.asarray(x) + nx * (np.asarray(y) + ny * np.asarray(z))


@dataclass(frozen=True)
class CleaningRules:
    """The data-preparation rules promised in the proposal, each switchable.

    A threshold of None turns that rule off. `CleaningRules.none()` turns every
    rule off, which reproduces the uncleaned matrix used during exploration.
    """

    one_experiment_per_gene: bool = True
    max_voxel_missing: float | None = 0.50
    drop_uninformative: bool = True
    uninformative_max_depth: int = 3
    max_experiment_missing: float | None = 0.20

    @classmethod
    def none(cls) -> "CleaningRules":
        """Rules that keep every experiment and every brain voxel."""
        return cls(
            one_experiment_per_gene=False,
            max_voxel_missing=None,
            drop_uninformative=False,
            max_experiment_missing=None,
        )


@dataclass(frozen=True)
class NamedSeed:
    """A seed voxel shown in figures, named by the structure it sits in.

    `xyz` pins the seed to one grid point. When it is None the query set picks
    an interior voxel of the structure in the left hemisphere.
    """

    acronym: str
    xyz: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class Config:
    """All settings for one run of the ISH pipeline."""

    # Where things live. `raw_dir` is read only; derived files go to `cache_dir`.
    raw_dir: Path = PROJECT_ROOT / "explore"
    cache_dir: Path = PROJECT_ROOT / "cache"

    grid: GridSpec = GridSpec()
    cleaning: CleaningRules = CleaningRules()

    # Which normalisation the search vectors use (see representation.py).
    representation: str = "log1p_z"
    pca_max_components: int = 256

    # Evaluation. The k values and the 1,000 queries follow the course's
    # similarity-search assignment.
    k_values: tuple[int, ...] = (1, 2, 10, 20, 100)
    baseline_depth: int = 1000
    spatial_depth: int = 250
    n_queries: int = 1000
    query_seed: int = 0
    anatomy_depths: tuple[int, ...] = (3, 5, 7, 9)
    min_structure_voxels: int = 30

    # The CP seed is the one drawn in the proposal's seed-map figure.
    named_seeds: tuple[NamedSeed, ...] = (
        NamedSeed("CP", (27, 16, 21)),
        NamedSeed("MOp5"),
        NamedSeed("CA1sp"),
        NamedSeed("VPM"),
        NamedSeed("ACB"),
    )

    # Timing protocol, identical for the flat baseline and every index.
    timing_threads: int = 8
    timing_repeats: int = 5

    # Allen Institute servers.
    api_url: str = "http://api.brain-map.org"
    agea_url: str = "http://mouse.brain-map.org/agea/data/P56/download"
    annotation_url: str = (
        "https://download.alleninstitute.org/informatics-archive/current-release/"
        "mouse_annotation/P56_Mouse_gridAnnotation.zip"
    )
