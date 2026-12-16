"""The reference atlas: structure labels on the expression grid and the structure tree.

Three index spaces are used across the project:
    flat index   0 .. n_points-1    every point of the 67 x 41 x 58 grid
    brain row    0 .. n_brain-1     grid points inside the brain, in flat order
    clean row    0 .. n_clean-1     brain voxels that survive cleaning (cleaning.py)
"""
from __future__ import annotations

import json
import re
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from .allen_api import AllenApi
from .config import Config, GridSpec

# Cortical layer suffixes of Allen acronyms, for example "MOp5" or "SSp-tr6a".
_LAYER_PATTERN = re.compile(r"(2/3|6a|6b|1|4|5|6)$")

# Display colour of a structure whose tree entry gives none.
UNCOLOURED = "#b0b0b0"


def find_raw_file(config: Config, relative: str) -> Path | None:
    """Locate a raw input file: first in the read-only raw folder, then in the cache."""
    for folder in (config.raw_dir, config.cache_dir / "raw"):
        if (folder / relative).exists():
            return folder / relative
    return None


def raw_download_path(config: Config, relative: str) -> Path:
    """Where a missing raw file is written when it has to be downloaded."""
    path = config.cache_dir / "raw" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class Ontology:
    """The Allen structure tree: every structure's acronym, name, depth, ancestors and display colour."""

    def __init__(self, root: dict):
        self._acronym: dict[int, str] = {}
        self._name: dict[int, str] = {}
        self._path: dict[int, tuple[int, ...]] = {}
        self._colour: dict[int, str] = {}
        self._walk(root, ())
        self._id_of = {acronym: sid for sid, acronym in self._acronym.items()}

    def _walk(self, node: dict, parents: tuple[int, ...]) -> None:
        path = parents + (node["id"],)
        self._acronym[node["id"]] = node["acronym"]
        self._name[node["id"]] = node["name"]
        self._path[node["id"]] = path
        triplet = node.get("color_hex_triplet")
        self._colour[node["id"]] = f"#{triplet}" if triplet else UNCOLOURED
        for child in node.get("children", []):
            self._walk(child, path)

    @classmethod
    def from_json(cls, path: Path) -> "Ontology":
        return cls(json.loads(Path(path).read_text())["msg"][0])

    def __len__(self) -> int:
        return len(self._path)

    def acronym(self, structure_id: int) -> str:
        return self._acronym[structure_id]

    def name(self, structure_id: int) -> str:
        return self._name[structure_id]

    def id_of(self, acronym: str) -> int:
        return self._id_of[acronym]

    def colour(self, structure_id: int) -> str:
        """Allen's display colour for the structure, as a hex string; a neutral grey when the tree gives none."""
        return self._colour[structure_id]

    def depth(self, structure_id: int) -> int:
        """Number of steps from the root; the root itself has depth 0."""
        return len(self._path[structure_id]) - 1

    def ancestor(self, structure_id: int, depth: int) -> int:
        """The structure's ancestor at `depth`, or 0 when the structure is shallower.

        Returning 0 instead of the structure itself keeps a shallow label from
        being scored as if it were a fine one.
        """
        path = self._path[structure_id]
        return path[depth] if depth < len(path) else 0

    def has_ancestor(self, structure_id: int, ancestor_id: int) -> bool:
        return ancestor_id in self._path[structure_id]

    def map_structures(self, structure_ids: np.ndarray, function) -> np.ndarray:
        """Apply `function(structure_id)` to an array of ids, evaluating each id once."""
        unique, inverse = np.unique(structure_ids, return_inverse=True)
        return np.array([function(int(sid)) for sid in unique])[inverse]

    def ancestors(self, structure_ids: np.ndarray, depth: int) -> np.ndarray:
        """Vectorised `ancestor`: 0 marks voxels whose label is shallower than `depth`."""
        return self.map_structures(structure_ids, lambda sid: self.ancestor(sid, depth))


class Atlas:
    """Structure labels on the expression grid, with one table row per brain voxel."""

    def __init__(self, grid: GridSpec, annotation: np.ndarray, ontology: Ontology):
        if annotation.size != grid.n_points:
            raise ValueError(f"annotation has {annotation.size} points, grid has {grid.n_points}")
        self.grid = grid
        self.annotation = annotation
        self.ontology = ontology
        # Brain row i is grid point brain_flat[i].
        self.brain_flat = np.flatnonzero(annotation > 0)

    @classmethod
    def load(cls, config: Config, api: AllenApi | None = None) -> "Atlas":
        """Read the annotation and structure tree, downloading either one if missing."""
        annotation_path = find_raw_file(config, "gridann/gridAnnotation.raw")
        if annotation_path is None:
            files = (api or AllenApi(config)).fetch_annotation()
            for name, content in files.items():
                raw_download_path(config, f"gridann/{name}").write_bytes(content)
            annotation_path = find_raw_file(config, "gridann/gridAnnotation.raw")

        ontology_path = find_raw_file(config, "ontology.json")
        if ontology_path is None:
            ontology_path = raw_download_path(config, "ontology.json")
            ontology_path.write_bytes((api or AllenApi(config)).fetch_ontology())

        annotation = np.fromfile(annotation_path, dtype=np.uint32)
        return cls(config.grid, annotation, Ontology.from_json(ontology_path))

    @property
    def n_brain_voxels(self) -> int:
        return len(self.brain_flat)

    @cached_property
    def voxels(self) -> pd.DataFrame:
        """One row per brain voxel, indexed by brain row."""
        grid, ontology = self.grid, self.ontology
        x, y, z = grid.flat_to_xyz(self.brain_flat)
        structure = self.annotation[self.brain_flat].astype(np.int64)
        return pd.DataFrame(
            {
                "flat": self.brain_flat,
                "x": x,
                "y": y,
                "z": z,
                "x_mm": x * grid.voxel_mm,
                "y_mm": y * grid.voxel_mm,
                "z_mm": z * grid.voxel_mm,
                "structure_id": structure,
                "acronym": ontology.map_structures(structure, ontology.acronym),
                "depth": ontology.map_structures(structure, ontology.depth),
                "hemisphere": np.where(z * grid.voxel_mm < grid.midline_mm, "L", "R"),
                "layer": ontology.map_structures(structure, self._isocortex_layer),
                "interior": self._interior_mask(),
            }
        )

    def _isocortex_layer(self, structure_id: int) -> str:
        """Cortical layer of an isocortex structure, or '' for anything else.

        The suffix test alone also matches piriform, entorhinal and cerebellar
        labels, so it is applied only below the Isocortex node.
        """
        if not self.ontology.has_ancestor(structure_id, self.ontology.id_of("Isocortex")):
            return ""
        match = _LAYER_PATTERN.search(self.ontology.acronym(structure_id))
        return match.group(1) if match else ""

    def _interior_mask(self) -> np.ndarray:
        """True for brain voxels whose six face neighbours carry the same structure label."""
        volume = self.annotation.reshape(self.grid.volume_shape)
        padded = np.pad(volume, 1, constant_values=0)
        centre = padded[1:-1, 1:-1, 1:-1]
        same = np.ones(volume.shape, dtype=bool)
        for axis in range(3):
            for shift in (-1, 1):
                neighbour = np.roll(padded, shift, axis=axis)[1:-1, 1:-1, 1:-1]
                same &= neighbour == centre
        return same.reshape(-1)[self.brain_flat]

    def brain_row_of(self, x: int, y: int, z: int) -> int:
        """Brain row of a grid point, or -1 when the point is outside the brain."""
        flat = int(self.grid.xyz_to_flat(x, y, z))
        position = int(np.searchsorted(self.brain_flat, flat))
        inside = position < len(self.brain_flat) and self.brain_flat[position] == flat
        return position if inside else -1

    def volume(self, values: np.ndarray, brain_rows: np.ndarray | None = None) -> np.ndarray:
        """Place per-voxel values into a (z, y, x) volume; everything else is NaN.

        `brain_rows` says which brain voxel each value belongs to. Leave it
        out when there is one value per brain voxel.
        """
        rows = np.arange(self.n_brain_voxels) if brain_rows is None else np.asarray(brain_rows)
        full = np.full(self.grid.n_points, np.nan, dtype=np.float32)
        full[self.brain_flat[rows]] = values
        return full.reshape(self.grid.volume_shape)
