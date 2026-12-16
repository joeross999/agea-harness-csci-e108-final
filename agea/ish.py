"""The Allen ISH expression data: one experiment per row, one brain voxel per column.

Values are expression energy (stained fraction times stain intensity) on the
200 micron grid. A value of -1 means the experiment has no data for that voxel;
0 is a real measurement.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .allen_api import AllenApi
from .atlas import Atlas, find_raw_file, raw_download_path
from .config import Config

MISSING = -1.0


class IshDataset:
    """Experiment table plus the experiments-by-voxels energy matrix."""

    def __init__(self, experiments: pd.DataFrame, expression: np.ndarray, atlas: Atlas):
        expected = (len(experiments), atlas.n_brain_voxels)
        if expression.shape != expected:
            raise ValueError(f"expression matrix is {expression.shape}, expected {expected}")
        self.experiments = experiments
        self.expression = expression
        self.atlas = atlas

    @classmethod
    def load(cls, config: Config, atlas: Atlas, api: AllenApi | None = None) -> "IshDataset":
        """Open the cached experiment list and matrix, downloading whatever is missing."""
        api = api or AllenApi(config)

        list_path = find_raw_file(config, "experiments.csv")
        if list_path is None:
            list_path = raw_download_path(config, "experiments.csv")
            api.list_experiments().to_csv(list_path, index=False)
        experiments = pd.read_csv(list_path)
        experiments = experiments[experiments["gene"].notna()].reset_index(drop=True)

        matrix_path = find_raw_file(config, "X_masked.npy")
        if matrix_path is None:
            matrix_path = raw_download_path(config, "X_masked.npy")
            np.save(matrix_path, cls._download_matrix(api, experiments, atlas))
        expression = np.load(matrix_path, mmap_mode="r")
        return cls(experiments, expression, atlas)

    @staticmethod
    def _download_matrix(api: AllenApi, experiments: pd.DataFrame, atlas: Atlas, workers: int = 12) -> np.ndarray:
        """Fetch every experiment's energy grid and keep the brain voxels.

        The matrix starts filled with the missing marker, so an experiment whose
        download fails stays marked as missing instead of looking like data.
        """
        matrix = np.full((len(experiments), atlas.n_brain_voxels), MISSING, dtype=np.float32)
        ids = experiments["experiment_id"].tolist()

        def fetch(row: int) -> tuple[int, np.ndarray | None]:
            try:
                return row, api.fetch_energy_grid(ids[row])[atlas.brain_flat]
            except RuntimeError as error:
                print(f"download failed for experiment {ids[row]}: {error}")
                return row, None

        with ThreadPoolExecutor(workers) as pool:
            for row, values in pool.map(fetch, range(len(ids))):
                if values is not None:
                    matrix[row] = values
        return matrix

    @property
    def n_experiments(self) -> int:
        return self.expression.shape[0]

    @property
    def n_voxels(self) -> int:
        return self.expression.shape[1]

    def missing_mask(self, block_rows: int = 512) -> np.ndarray:
        """Boolean experiments-by-voxels array, True where there is no measurement.

        Built block by block so the full float matrix is never held in memory.
        """
        mask = np.empty(self.expression.shape, dtype=bool)
        for start in range(0, self.n_experiments, block_rows):
            stop = start + block_rows
            mask[start:stop] = self.expression[start:stop] < 0
        return mask


class OfficialMaps:
    """Allen's own AGEA correlation maps, fetched once per seed voxel and cached.

    Each map is keyed by the seed's grid coordinate, so a map can never be
    paired with the wrong seed.
    """

    def __init__(self, config: Config, atlas: Atlas, api: AllenApi | None = None):
        self.folder = config.cache_dir / "official_maps"
        self.atlas = atlas
        self.api = api or AllenApi(config)

    def get(self, x: int, y: int, z: int) -> np.ndarray:
        """Official correlation of the seed at (x, y, z) with every brain voxel; NaN where absent."""
        path = self.folder / f"{x}_{y}_{z}.npy"
        if not path.exists():
            self.folder.mkdir(parents=True, exist_ok=True)
            values = self.api.fetch_agea_map(x, y, z)[self.atlas.brain_flat].astype(np.float32)
            values[values == MISSING] = np.nan
            np.save(path, values)
        return np.load(path)
