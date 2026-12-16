"""MERFISH cell-level search on the same harness as the ISH (AGEA) side.

Decisions M01 to M11 in `AGEA_at_Scale_merfish_spec.md` (section 7a) set what is built here:

    cells          the cells with atlas (CCF) coordinates (M01), at cell level only (M07)
    test switch    optionally only some sections, for testing (M08)
    cleaning       adjustable cell and gene filters, all off by default (M09)
    vectors        log1p, z-score per gene, centre each cell, unit length, so the inner
                   product is Pearson correlation, as for ISH (M02)
    queries        1,000 cells, the named seed cells among them (M04, M10)
    exact answers  for the queries only, 100 deep; no full similarity rows, so no nDCG (M03)
    baselines      random cells within a tunable radius of each query, and random cells (M06)
    labels         Wu-Palmer similarity between cells' own atlas labels, and between their
                   cell-type labels, the latter marked circular (M10); index rows carry
                   both, as `wu_palmer@k` and `wu_palmer_cell_type@k` (M11)

`MerfishWorkspace` mirrors `IshWorkspace`: each artifact is built the first time it is
asked for, cached under cache/merfish/ with the settings that made it, and loaded from the
cache afterwards. Index rows go through the shared `Benchmark`, so they have the same
columns as the ISH rows, minus nDCG.

    import agea
    from agea import IndexSpec
    from agea.merfish import MerfishConfig, MerfishWorkspace

    agea.show_progress()
    merfish = MerfishWorkspace(MerfishConfig())
    merfish.attrition                  # what was loaded and what cleaning removed
    merfish.flat_probe()               # speed of exact search, before any index (M04)
    bench = merfish.benchmark()
    bench.run(IndexSpec("Flat", "flat", "Flat"))
    merfish.label_table()              # exact, nearby and random lists on the label scores
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from .anatomy import wu_palmer_table
from .baseline import ExactSearch, NeighborLists
from .cache import CacheEntry, CacheStore, digest
from .config import PROJECT_ROOT
from .harness import Benchmark, ResultsTable
from .queries import QuerySet
from .representation import Representation, VectorSet
from .timing import QueryTimer

log = logging.getLogger(__name__)


# ----- settings ----------------------------------------------------------------


@dataclass(frozen=True)
class MerfishCleaning:
    """Cell and gene filters (M09). A threshold of None turns that rule off.

    Allen already removed cells outside 15 or more genes detected, 40 to 3,000
    transcripts and 100 to 3,000 cubic microns (Yao et al. 2023, Methods), so
    every rule starts off; set them after looking at the profile.

    min_genes           genes detected per cell, at least
    min_counts          transcripts per cell (panel genes only), at least
    max_counts          transcripts per cell (panel genes only), at most
    min_gene_detection  share of loaded cells in which a gene is detected, at least
    """

    min_genes: int | None = None
    min_counts: float | None = None
    max_counts: float | None = None
    min_gene_detection: float | None = None

    def apply(self, transcripts: np.ndarray, genes_detected: np.ndarray,
              gene_detection: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        """Keep-masks for cells and genes, and one attrition row per rule, applied in order.

        Gene detection is measured over every loaded cell, before the cell rules.
        """
        keep_cells = np.ones(len(transcripts), dtype=bool)
        keep_genes = np.ones(len(gene_detection), dtype=bool)
        rows: list[dict] = []

        def record(rule: str, setting: str) -> None:
            rows.append(_attrition_row(rule, setting, int(keep_cells.sum()), int(keep_genes.sum())))

        if self.min_genes is not None:
            keep_cells &= genes_detected >= self.min_genes
        record("genes detected per cell", _setting("at least", self.min_genes))
        if self.min_counts is not None:
            keep_cells &= transcripts >= self.min_counts
        record("transcripts per cell", _setting("at least", self.min_counts))
        if self.max_counts is not None:
            keep_cells &= transcripts <= self.max_counts
        record("transcripts per cell", _setting("at most", self.max_counts))
        if self.min_gene_detection is not None:
            keep_genes &= gene_detection >= self.min_gene_detection
        record("gene detection", _setting("in at least this share of cells:", self.min_gene_detection))
        return keep_cells, keep_genes, rows


@dataclass(frozen=True)
class MerfishConfig:
    """All settings for the MERFISH side. Separate from the ISH `Config`, which stays unchanged (D11)."""

    # Inputs are read from `raw_dir` and never written; derived files go to `cache_dir`.
    raw_dir: Path = PROJECT_ROOT / "explore"
    cache_dir: Path = PROJECT_ROOT / "cache"
    expression_file: str = ("data/abc_atlas/expression_matrices/MERFISH-C57BL6J-638850/20230830/"
                            "C57BL6J-638850-raw.h5ad")
    cell_table_file: str = "out_merfish/cells_grid.parquet"
    # Recorded with every cached artifact (requirement A3).
    source_versions: tuple[tuple[str, str], ...] = (
        ("expression matrix", "20230830"),
        ("cell metadata with coordinates", "20231215"),
        ("gene table", "20241115"),
        ("manifest", "releases/20261130"),
    )

    # Test switch (M08): read only these `brain_section_label` values. Never for reported results.
    sections: tuple[str, ...] | None = None
    cleaning: MerfishCleaning = MerfishCleaning()
    blank_prefix: str = "blank"          # features whose gene symbol starts with this are blank codewords
    representation: str = "log1p_z"

    # Labels, coarse to fine. The cell table has no organ column, so anatomy starts at category.
    anatomy_columns: tuple[str, ...] = ("parcellation_category", "parcellation_division",
                                        "parcellation_structure", "parcellation_substructure")
    anatomy_coarse_max_depth: int = 2    # no structure-level label: coarse, as D25 does for ISH
    cell_type_columns: tuple[str, ...] = ("class", "subclass", "supertype", "cluster")

    # Queries (M04, M10) and evaluation (M03).
    n_queries: int = 1000
    query_seed: int = 0
    named_seeds: tuple[str, ...] = ("CP", "MOp5", "CA1sp", "VPM", "ACB")
    midline_mm: float = 5.7              # left hemisphere is z_ccf below this (requirement A8)
    k_values: tuple[int, ...] = (1, 10, 100)
    nearby_radius_mm: float = 0.6        # M06: matches the ball filled by the 100 nearest ISH voxels

    # Timing protocol, as for ISH (D13, D18). Set `timing_latency_sample` to cap single-query timing.
    timing_threads: int = 8
    timing_repeats: int = 10
    timing_latency_sample: int | None = None

    @property
    def cell_columns(self) -> tuple[str, ...]:
        """Columns read from the cell table."""
        return ("brain_section_label", "x_ccf", "y_ccf", "z_ccf", *self.anatomy_columns, *self.cell_type_columns)


def _setting(text: str, value) -> str:
    return "off" if value is None else f"{text} {value:g}"


def _attrition_row(rule: str, setting: str, cells: int, genes: int) -> dict:
    return {"rule": rule, "setting": setting, "cells": cells, "genes": genes}


# ----- reading the files ---------------------------------------------------------


@dataclass
class RawCounts:
    """Everything read from disk, before cleaning. Rows of `counts` follow `cells`."""

    cells: pd.DataFrame            # index cell_label; in the order of the expression file
    counts: np.ndarray             # float32, cells by panel genes
    genes: np.ndarray              # gene symbols of the columns of `counts`
    blank_counts: np.ndarray       # per cell, summed over the blank codewords
    transcripts: np.ndarray        # per cell, summed over the panel genes
    genes_detected: np.ndarray     # per cell, panel genes with a count above zero
    gene_cells: np.ndarray         # per gene, cells in which it is detected
    n_blanks: int
    attrition: list[dict]


class MerfishReader:
    """Reads the cell table and the matching rows of the expression file. Both are only read."""

    def __init__(self, config: MerfishConfig):
        self.config = config

    def cell_table(self) -> pd.DataFrame:
        """Cells with atlas coordinates, indexed by cell_label, with the columns the project uses."""
        table = pd.read_parquet(self.config.raw_dir / self.config.cell_table_file)
        if "cell_label" in table.columns:
            table = table.set_index("cell_label")
        missing = [column for column in self.config.cell_columns if column not in table.columns]
        if missing:
            raise ValueError(f"the cell table has no column(s) {missing}")
        table = table[list(self.config.cell_columns)]
        table.index = pd.Index(table.index.astype(str), name="cell_label")
        return table

    def read(self) -> RawCounts:
        """Join the cell table to the expression file on cell_label and read the counts, section by section."""
        import anndata

        config = self.config
        cells = self.cell_table()
        log.info("cell table: %d cells with atlas coordinates", len(cells))
        adata = anndata.read_h5ad(config.raw_dir / config.expression_file, backed="r")
        try:
            file_labels = pd.Index(adata.obs.index.astype(str))
            symbols = adata.var["gene_symbol"].astype(str).to_numpy()
            n_features = len(symbols)
            attrition = [
                _attrition_row("expression file", "every row", adata.n_obs, n_features),
                _attrition_row("cell table", "cells with atlas coordinates (M01)", len(cells), n_features),
            ]

            # Join on cell_label; row order of the two files is never assumed (requirement A4).
            rows = file_labels.get_indexer(cells.index)
            found = np.flatnonzero(rows >= 0)
            cells, rows = cells.iloc[found], rows[found]
            attrition.append(_attrition_row("joined", "in both files, on cell_label", len(cells), n_features))

            if config.sections is not None:
                chosen = np.flatnonzero(cells["brain_section_label"].isin(config.sections).to_numpy())
                cells, rows = cells.iloc[chosen], rows[chosen]
                attrition.append(_attrition_row("sections (test switch, M08)", ", ".join(config.sections),
                                                len(cells), n_features))

            blank = pd.Series(symbols).str.lower().str.startswith(config.blank_prefix.lower()).to_numpy()
            attrition.append(_attrition_row("blank codewords", f"{int(blank.sum())} removed from the features",
                                            len(cells), int((~blank).sum())))

            # Read in file order: one contiguous pass is faster than jumping about.
            order = np.argsort(rows, kind="stable")
            cells, rows = cells.iloc[order], rows[order]
            sections = cells["brain_section_label"].astype(str).to_numpy()
            counts, blank_counts, transcripts, genes_detected, gene_cells = self._read_rows(adata, rows, sections, blank)
        finally:
            adata.file.close()

        return RawCounts(cells, counts, symbols[~blank], blank_counts, transcripts, genes_detected,
                         gene_cells, int(blank.sum()), attrition)

    @staticmethod
    def _read_rows(adata, rows: np.ndarray, sections: np.ndarray, blank: np.ndarray):
        """Counts for the given file rows, read one section at a time, with the profile taken on the way."""
        genes, blanks = np.flatnonzero(~blank), np.flatnonzero(blank)
        n = len(rows)
        counts = np.empty((n, len(genes)), dtype=np.float32)
        blank_counts = np.empty(n, dtype=np.float32)
        transcripts = np.empty(n, dtype=np.float64)
        genes_detected = np.empty(n, dtype=np.int32)
        gene_cells = np.zeros(len(genes), dtype=np.int64)

        names = pd.unique(sections)
        log.info("reading %d cells from %d sections", n, len(names))
        for number, section in enumerate(names, start=1):
            positions = np.flatnonzero(sections == section)   # increasing, so the file rows are too
            block = adata[rows[positions]].to_memory().X
            block = block.toarray() if hasattr(block, "toarray") else np.asarray(block)
            block = block.astype(np.float32, copy=False)
            panel = block[:, genes]
            detected = panel > 0
            counts[positions] = panel
            blank_counts[positions] = block[:, blanks].sum(axis=1)
            transcripts[positions] = panel.sum(axis=1, dtype=np.float64)
            genes_detected[positions] = detected.sum(axis=1)
            gene_cells += detected.sum(axis=0)
            if number % 10 == 0 or number == len(names):
                log.info("read %d of %d sections", number, len(names))
        return counts, blank_counts, transcripts, genes_detected, gene_cells


# ----- search vectors ---------------------------------------------------------------


def pearson_vectors(counts: np.ndarray, chunk_rows: int = 100_000) -> np.ndarray:
    """Turn a float32 cells-by-genes count matrix, in place, into centred unit rows.

    log1p, then a z-score per gene over all cells, then each cell centred and
    scaled to unit length, so the inner product of two rows is the Pearson
    correlation of their z-scored profiles (M02). These are the steps of the
    ISH `LogZScore` representation; MERFISH has no missing values to fill.
    The work is done in blocks of rows, so no full-size temporary array is
    made, and each finished block passes the shared invariant checks.
    """
    np.log1p(counts, out=counts)
    n = len(counts)
    total = np.zeros(counts.shape[1])
    squares = np.zeros(counts.shape[1])
    for start in range(0, n, chunk_rows):
        block = counts[start:start + chunk_rows].astype(np.float64)
        total += block.sum(axis=0)
        squares += (block * block).sum(axis=0)
    mean = total / n
    std = np.sqrt(np.maximum(squares / n - mean ** 2, 0.0))
    std[std < 1e-9] = 1.0  # a gene that never varies contributes nothing
    mean, std = mean.astype(np.float32), std.astype(np.float32)

    for start in range(0, n, chunk_rows):
        block = counts[start:start + chunk_rows]  # a view: changes land in `counts`
        block -= mean
        block /= std
        block -= block.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        if not np.all(norms > 0):
            raise ValueError(f"{int((norms == 0).sum())} cells have a constant gene vector; "
                             "a cleaning rule on genes detected per cell would remove them")
        block /= norms
        Representation.check(block)
    return counts


# ----- queries, exact answers and baselines ---------------------------------------------


def locate_named_cell(cells: pd.DataFrame, acronym: str, config: MerfishConfig,
                      rng: np.random.Generator) -> int | None:
    """Row of a random cell labelled `acronym`, searched from the finest label column up.

    A left-hemisphere cell is preferred, as for the ISH named seeds. None when no
    cell carries the label.
    """
    left = cells["z_ccf"].to_numpy() < config.midline_mm
    for column in reversed(config.anatomy_columns):
        matches = cells[column].eq(acronym).fillna(False).to_numpy(dtype=bool)
        if matches.any():
            pool = np.flatnonzero(matches & left) if (matches & left).any() else np.flatnonzero(matches)
            return int(rng.choice(pool))
    return None


def build_query_table(cells: pd.DataFrame, config: MerfishConfig) -> pd.DataFrame:
    """The fixed query set: the named seed cells that exist, then seeded random cells up to `n_queries`."""
    rng = np.random.default_rng(config.query_seed)
    named_rows, named_labels = [], []
    for acronym in config.named_seeds:
        row = locate_named_cell(cells, acronym, config, rng)
        if row is None:
            log.info("named seed %s: no cell carries that label; left out", acronym)
            continue
        named_rows.append(row)
        named_labels.append(acronym)

    pool = np.setdiff1d(np.arange(len(cells)), named_rows)
    n_random = min(config.n_queries - len(named_rows), len(pool))
    random_rows = rng.choice(pool, size=n_random, replace=False)
    rows = np.concatenate([np.asarray(named_rows, dtype=np.int64), random_rows.astype(np.int64)])

    table = cells.iloc[rows].reset_index()
    table.insert(0, "clean_row", rows)   # the row of each query in the search vectors
    table["named"] = named_labels + [""] * n_random
    return table


class QueryTruth:
    """Exact neighbours of the query set only (M03).

    It offers what `Benchmark` reads from `ExactBaseline`: `for_queries()`, whose
    result has `.ids` and `.scores`, and `query_similarity`. The latter is None,
    because no full similarity row is kept per query (about 15 MB each at this
    size), so the harness leaves nDCG out of MERFISH rows.
    """

    def __init__(self, neighbors: NeighborLists, query_rows: np.ndarray):
        self.neighbors = neighbors
        self.query_rows = np.asarray(query_rows)
        self.query_similarity = None

    def for_queries(self) -> NeighborLists:
        return self.neighbors

    @classmethod
    def compute(cls, vectors: VectorSet, query_rows: np.ndarray, depth: int) -> "QueryTruth":
        log.info("exact search for %d queries over %d cells, %d deep", len(query_rows), vectors.n, depth)
        return cls(ExactSearch(vectors).neighbors(np.asarray(query_rows), depth), query_rows)

    def save(self, entry: CacheEntry) -> None:
        entry.save_array("ids", self.neighbors.ids)
        entry.save_array("scores", self.neighbors.scores)
        entry.save_array("query_rows", self.query_rows)
        entry.commit(depth=self.neighbors.depth)

    @classmethod
    def load(cls, entry: CacheEntry) -> "QueryTruth":
        neighbors = NeighborLists(entry.load_array("ids"), entry.load_array("scores"), "ip")
        return cls(neighbors, entry.load_array("query_rows"))


def nearby_sample(coordinates: np.ndarray, query_rows: np.ndarray, radius: float, depth: int,
                  rng: np.random.Generator) -> np.ndarray:
    """`depth` cells drawn at random, without replacement, from those within `radius` of each query (M06).

    A KD-tree on the three atlas coordinates finds the cells in reach; the query
    itself is excluded. A query with fewer cells in reach is padded with -1,
    which every score counts as a miss.
    """
    from sklearn.neighbors import KDTree

    tree = KDTree(coordinates)
    found = tree.query_radius(coordinates[query_rows], r=radius)
    lists = np.full((len(query_rows), depth), -1, dtype=np.int64)
    for i, (query, ids) in enumerate(zip(query_rows, found)):
        ids = ids[ids != query]
        if len(ids) > depth:
            ids = rng.choice(ids, size=depth, replace=False)
        lists[i, :len(ids)] = ids
    return lists


# ----- label scores ----------------------------------------------------------------------


def label_paths(cells: pd.DataFrame, columns) -> np.ndarray:
    """Each cell's path through the label columns, coarse to fine, as integer codes; 0 where absent.

    A level is absent when it is missing, contains "unassigned", or repeats the
    level above (a structure with no subdivision); every level below an absent
    one is absent too. This is the path format `anatomy.wu_palmer_table` takes.
    """
    n = len(cells)
    paths = np.zeros((n, len(columns)), dtype=np.int64)
    present = np.ones(n, dtype=bool)
    above = None
    for level, column in enumerate(columns):
        values = cells[column]
        text = values.astype(object).where(values.notna(), "").astype(str)
        words = text.to_numpy(dtype=object)
        absent = (words == "") | text.str.contains("unassigned", case=False, regex=False).to_numpy(dtype=bool)
        if above is not None:
            absent |= words == above
        present &= ~absent
        codes, _ = pd.factorize(text)
        paths[:, level] = np.where(present, codes + 1, 0)
        above = words
    return paths


class CellLabelScorer:
    """Wu-Palmer similarity between cells' own labels (M10).

    Built from `label_paths`; the table holds one row per distinct path, so it
    stays small. `graded` follows the same rules as `AnatomyScorer.graded` (D25)
    and has the same signature, so the shared `Benchmark` uses it unchanged.
    """

    def __init__(self, paths: np.ndarray, coarse_max_depth: int = 0):
        unique, codes = np.unique(paths, axis=0, return_inverse=True)
        self.codes = np.asarray(codes).reshape(-1)       # each cell's row in the table
        self.table = wu_palmer_table(unique)
        depth = (unique != 0).sum(axis=1)
        self.coarse = depth[self.codes] <= coarse_max_depth

    def graded(self, neighbors: np.ndarray, query_rows: np.ndarray, k: int) -> np.ndarray:
        """Mean similarity between each query's label and those of its first k neighbours.

        A coarse neighbour, or a missing result (-1), scores zero; a coarse query gets NaN.
        """
        query_rows = np.asarray(query_rows)
        top = np.asarray(neighbors)[:, :k]
        rows = np.clip(top, 0, None)
        values = self.table[self.codes[query_rows][:, None], self.codes[rows]]
        values = np.where((top >= 0) & ~self.coarse[rows], values, 0.0)
        scores = values.mean(axis=1, dtype=float)
        scores[self.coarse[query_rows]] = np.nan
        return scores


# ----- workspace -------------------------------------------------------------------------


class MerfishWorkspace:
    """Lazily built, cached access to every MERFISH artifact, in the style of `IshWorkspace`."""

    def __init__(self, config: MerfishConfig | None = None):
        self.config = config or MerfishConfig()
        self.store = CacheStore(self.config.cache_dir / "merfish")
        self.timer = QueryTimer(self.config.timing_threads, self.config.timing_repeats,
                                self.config.timing_latency_sample)

    def _entry(self, name: str, stamp: dict) -> CacheEntry:
        """The cache entry for one step, with a progress line saying whether it is loaded or built."""
        entry = self.store.entry(name, stamp)
        status = "loading from cache" if entry.exists else "not cached, building now"
        log.info("merfish %s: %s (%s)", name, status, entry.folder.name)
        return entry

    @property
    def depth(self) -> int:
        """Neighbours kept per query: the largest k."""
        return max(self.config.k_values)

    # ----- cells, cleaning and vectors (built together, one read of the file) ----------

    @cached_property
    def _clean_stamp(self) -> dict:
        config = self.config
        return {
            "files": [config.cell_table_file, config.expression_file],
            "versions": config.source_versions,
            "sections": config.sections,
            "columns": config.cell_columns,
            "blank_prefix": config.blank_prefix,
            "cleaning": config.cleaning,
        }

    @cached_property
    def _vectors_stamp(self) -> dict:
        return {"clean": digest(self._clean_stamp), "representation": self.config.representation}

    @cached_property
    def _entries(self) -> tuple[CacheEntry, CacheEntry]:
        cells_entry = self._entry("cells", self._clean_stamp)
        vectors_entry = self._entry("vectors", self._vectors_stamp)
        if not (cells_entry.exists and vectors_entry.exists):
            self._build(cells_entry, vectors_entry)
        return cells_entry, vectors_entry

    def _build(self, cells_entry: CacheEntry, vectors_entry: CacheEntry) -> None:
        """Read the files once, profile and clean, build the vectors, and cache all of it."""
        raw = MerfishReader(self.config).read()
        detection = raw.gene_cells / max(len(raw.cells), 1)
        keep_cells, keep_genes, rule_rows = self.config.cleaning.apply(raw.transcripts, raw.genes_detected, detection)

        attrition = pd.DataFrame(raw.attrition + rule_rows)
        profile = pd.DataFrame({
            "cell_label": raw.cells.index.to_numpy(),
            "brain_section_label": raw.cells["brain_section_label"].to_numpy(),
            "transcripts": raw.transcripts,
            "genes_detected": raw.genes_detected,
            "blank_counts": raw.blank_counts,
            "kept": keep_cells,
        })
        genes = pd.DataFrame({"gene_symbol": raw.genes, "detection": detection, "kept": keep_genes})
        cells = raw.cells.iloc[np.flatnonzero(keep_cells)].reset_index()
        counts, n_blanks = raw.counts, raw.n_blanks
        del raw  # so a filtered copy below does not hold two full matrices at once

        if not keep_cells.all():
            counts = counts[keep_cells]
        if not keep_genes.all():
            counts = np.ascontiguousarray(counts[:, keep_genes])
        log.info("vectors: log1p, z-score per gene, centre and scale each cell (%d cells by %d genes)", *counts.shape)
        pearson_vectors(counts)

        vectors_entry.save_array("vectors", counts)
        vectors_entry.commit(shape=list(counts.shape))
        for key, table in (("cells", cells), ("profile", profile), ("genes", genes), ("attrition", attrition)):
            cells_entry.save_table(key, table)
        cells_entry.commit(n_cells=len(cells), n_genes=int(keep_genes.sum()), n_blank_codewords=n_blanks)

    @cached_property
    def cells(self) -> pd.DataFrame:
        """Kept cells, one row per search vector and in the same order; index cell_label."""
        return self._entries[0].load_table("cells").set_index("cell_label")

    @cached_property
    def profile(self) -> pd.DataFrame:
        """Per loaded cell (before cleaning): transcripts, genes detected, blank counts, and whether it was kept."""
        return self._entries[0].load_table("profile")

    @cached_property
    def genes(self) -> pd.DataFrame:
        """Per panel gene: the share of loaded cells in which it is detected, and whether it was kept."""
        return self._entries[0].load_table("genes")

    @cached_property
    def attrition(self) -> pd.DataFrame:
        """Cells and genes after each loading step and cleaning rule."""
        return self._entries[0].load_table("attrition")

    @cached_property
    def vectors(self) -> VectorSet:
        """Centred unit vectors, one row per kept cell; inner product is Pearson correlation."""
        name = f"merfish/{self.config.representation}" + ("/test" if self.config.sections else "")
        return VectorSet(name, self._entries[1].load_array("vectors"), "ip", self._vectors_stamp)

    def profile_summary(self) -> pd.Series:
        """The profile in a few numbers (requirement B1)."""
        profile = self.profile
        n_genes = len(self.genes)
        n_blanks = max(self._entries[0].details()["n_blank_codewords"], 1)
        transcripts = profile["transcripts"]
        per_section = profile.groupby("brain_section_label").size()
        return pd.Series({
            "cells loaded": len(profile),
            "cells kept": int(profile["kept"].sum()),
            "panel genes": n_genes,
            "transcripts per cell, median": float(transcripts.median()),
            "transcripts per cell, 5th to 95th percentile":
                f"{transcripts.quantile(0.05):.0f} to {transcripts.quantile(0.95):.0f}",
            "genes detected per cell, median": float(profile["genes_detected"].median()),
            "share of zero entries": 1.0 - float(profile["genes_detected"].sum()) / (len(profile) * n_genes),
            "blank counts per cell per codeword, mean": float(profile["blank_counts"].mean()) / n_blanks,
            "sections": len(per_section),
            "cells per section, min / median / max":
                f"{per_section.min()} / {per_section.median():.0f} / {per_section.max()}",
        })

    # ----- queries and exact answers ------------------------------------------------------

    @cached_property
    def _query_stamp(self) -> dict:
        config = self.config
        return {
            "cells": digest(self._clean_stamp),
            "n_queries": config.n_queries,
            "seed": config.query_seed,
            "named_seeds": config.named_seeds,
            "label_columns": config.anatomy_columns,
            "midline_mm": config.midline_mm,
        }

    @cached_property
    def queries(self) -> QuerySet:
        entry = self._entry("queries", self._query_stamp)
        if not entry.exists:
            entry.save_table("queries", build_query_table(self.cells, self.config))
            entry.commit()
        return QuerySet(entry.load_table("queries"))

    @cached_property
    def truth(self) -> QueryTruth:
        """Exact neighbours of the queries in the full gene space: what every index is scored against."""
        stamp = {"vectors": digest(self._vectors_stamp), "queries": digest(self._query_stamp), "depth": self.depth}
        entry = self._entry("truth", stamp)
        if not entry.exists:
            QueryTruth.compute(self.vectors, self.queries.rows, self.depth).save(entry)
        return QueryTruth.load(entry)

    def flat_probe(self, single_queries: int = 20) -> dict:
        """Time exact search before any index is built (M04). Nothing is stored.

        One batch of all queries and `single_queries` single queries; the full
        protocol runs later, when the Flat specification goes through the harness.
        """
        search = ExactSearch(self.vectors)
        timer = QueryTimer(self.config.timing_threads, repeats=1, latency_sample=single_queries)
        queries = np.ascontiguousarray(self.vectors.vectors[self.queries.rows])
        timing = timer.measure(search.search, queries, self.depth + 1).as_dict()
        log.info("flat probe on %d cells: %.2f s per 1,000 queries; single query %.1f ms (median of %d)",
                 self.vectors.n, timing["seconds_per_1000_queries"], timing["latency_ms_median"], single_queries)
        return timing

    # ----- benchmark ----------------------------------------------------------------------

    @cached_property
    def results(self) -> ResultsTable:
        stamp = {"vectors": self._vectors_stamp, "queries": self._query_stamp, "depth": self.depth}
        return ResultsTable(self.store.root / f"results-{digest(stamp)}.csv")

    def benchmark(self) -> Benchmark:
        """The shared harness over the full gene space. PCA goes in the factory string, e.g. "PCA64,HNSW32".

        Rows carry two label scores: anatomy in `wu_palmer@k` and cell type in
        `wu_palmer_cell_type@k` (circular; compare indexes with Flat, not with the baselines).
        """
        return Benchmark(self.vectors, self.queries, self.truth, None, self.config.k_values,
                         self.timer, self.results, self.anatomy,
                         extra_label_scorers={"cell_type": self.cell_types})

    # ----- labels and baselines -----------------------------------------------------------

    @cached_property
    def anatomy(self) -> CellLabelScorer:
        """Wu-Palmer on the cells' own parcellation labels; the harness's `wu_palmer@k` columns."""
        paths = label_paths(self.cells, self.config.anatomy_columns)
        return CellLabelScorer(paths, self.config.anatomy_coarse_max_depth)

    @cached_property
    def cell_types(self) -> CellLabelScorer:
        """Wu-Palmer on class, subclass, supertype and cluster; the harness's `wu_palmer_cell_type@k` columns.

        Circular: Allen assigned these labels from the same genes.
        """
        return CellLabelScorer(label_paths(self.cells, self.config.cell_type_columns), coarse_max_depth=0)

    @cached_property
    def nearby(self) -> np.ndarray:
        """Spatial baseline (M06): random cells within `nearby_radius_mm` of each query."""
        coordinates = self.cells[["x_ccf", "y_ccf", "z_ccf"]].to_numpy(dtype=np.float64)
        rng = np.random.default_rng([self.config.query_seed, 1])
        return nearby_sample(coordinates, self.queries.rows, self.config.nearby_radius_mm, self.depth, rng)

    @cached_property
    def random(self) -> np.ndarray:
        """Chance baseline: random cells for each query (the query itself is not excluded; the odds are negligible)."""
        rng = np.random.default_rng([self.config.query_seed, 2])
        return rng.integers(0, len(self.cells), size=(len(self.queries), self.depth))

    def label_table(self) -> pd.DataFrame:
        """Label scores of the exact neighbours against the nearby and random baselines."""
        query_rows = self.queries.rows
        lists = {
            "exact neighbours": self.truth.for_queries().ids,
            f"random cells within {self.config.nearby_radius_mm:g} mm": self.nearby,
            "random cells": self.random,
        }
        rows = []
        for name, ids in lists.items():
            row = {"list": name}
            for k in (10, self.depth):
                anatomy = self.anatomy.graded(ids, query_rows, k)
                row[f"anatomy wu_palmer@{k}"] = float(np.nanmean(anatomy))
                row[f"cell type wu_palmer@{k} (circular)"] = float(np.nanmean(self.cell_types.graded(ids, query_rows, k)))
            row["queries scored on anatomy"] = int(np.isfinite(anatomy).sum())
            rows.append(row)
        return pd.DataFrame(rows)

    def seed_similarity(self, row: int) -> np.ndarray:
        """Correlation of one cell with every cell: the cell-level version of an AGEA map."""
        vectors = self.vectors.vectors
        return vectors @ vectors[row]
