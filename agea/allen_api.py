"""Network access to the Allen Institute's public servers.

This is the only module that talks to the network. Everything it returns is
cached by its callers, so it runs only when a cache file is missing.
"""
from __future__ import annotations

import io
import json
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .config import Config

# Coronal ISH experiments that passed quality control. The treatment filter
# matters: without it the same query also returns Nissl reference series,
# which have no gene and no expression grid.
_EXPERIMENT_CRITERIA = (
    "model::SectionDataSet,rma::criteria,[failed$eq'false'],"
    "products[abbreviation$eq'Mouse'],plane_of_section[name$eq'coronal'],"
    "treatments[name$eq'ISH'],rma::include,genes"
)


class AllenApi:
    """Downloads experiment lists, expression grids, the atlas and official AGEA maps."""

    def __init__(self, config: Config, timeout: float = 60.0, retries: int = 4):
        self.config = config
        self.timeout = timeout
        self.retries = retries

    def _get(self, url: str) -> bytes:
        """Fetch a URL, retrying with a growing pause between attempts."""
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as response:
                    return response.read()
            except Exception as error:  # network errors are retried, then re-raised
                last_error = error
                time.sleep(1 + attempt)
        raise RuntimeError(f"could not fetch {url}") from last_error

    def _query(self, criteria: str, page_size: int = 2000) -> list[dict]:
        """Run a paged query against the Allen data API and return every row."""
        rows: list[dict] = []
        while True:
            url = (
                f"{self.config.api_url}/api/v2/data/query.json?criteria={criteria},"
                f"rma::options[num_rows$eq{page_size}][start_row$eq{len(rows)}]"
            )
            for raw, encoded in (("[", "%5B"), ("]", "%5D"), ("$", "%24"), ("'", "%27")):
                url = url.replace(raw, encoded)
            page = json.loads(self._get(url))
            rows.extend(page["msg"])
            if not page["msg"] or len(rows) >= page["total_rows"]:
                return rows

    def list_experiments(self) -> pd.DataFrame:
        """One row per coronal ISH experiment: id, gene symbol, Entrez id, specimen."""
        records = []
        for row in self._query(_EXPERIMENT_CRITERIA):
            gene = row["genes"][0] if row["genes"] else {}
            records.append(
                {
                    "experiment_id": row["id"],
                    "gene": gene.get("acronym"),
                    "entrez_id": gene.get("entrez_id"),
                    "specimen_id": row["specimen_id"],
                }
            )
        return pd.DataFrame.from_records(records)

    def fetch_energy_grid(self, experiment_id: int) -> np.ndarray:
        """Expression energy of one experiment on the full grid; -1 marks no data."""
        url = f"{self.config.api_url}/grid_data/download/{experiment_id}?include=energy"
        archive = zipfile.ZipFile(io.BytesIO(self._get(url)))
        return np.frombuffer(archive.read("energy.raw"), dtype="<f4")

    def fetch_annotation(self) -> dict[str, bytes]:
        """The structure-id volume on the expression grid, with its header file."""
        archive = zipfile.ZipFile(io.BytesIO(self._get(self.config.annotation_url)))
        return {name: archive.read(name) for name in ("gridAnnotation.raw", "gridAnnotation.mhd")}

    def fetch_ontology(self) -> bytes:
        """The Allen structure graph (structure tree) as JSON text."""
        return self._get(f"{self.config.api_url}/api/v2/structure_graph_download/1.json")

    def fetch_agea_map(self, x: int, y: int, z: int) -> np.ndarray:
        """Allen's official AGEA correlation map for the seed at grid point (x, y, z).

        Returned on the full grid; -1 marks voxels the official map does not cover.
        """
        microns = int(round(self.config.grid.voxel_mm * 1000))
        url = f"{self.config.agea_url}?seed={x * microns},{y * microns},{z * microns}&age=P56"
        archive = zipfile.ZipFile(io.BytesIO(self._get(url)))
        raw_name = next(name for name in archive.namelist() if name.endswith(".raw"))
        return np.frombuffer(archive.read(raw_name), dtype="<f4")
