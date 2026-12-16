# agea: helper library for "AGEA at Scale"

Code behind the final project report for CSCI E-108 (Harvard Extension School, Fall 2026). The project measures what approximate nearest-neighbour search and compression cost on the Allen mouse-brain ISH atlas (the data behind AGEA), then applies selected indexes and graph clustering to the MERFISH whole-brain cell atlas.

The report notebook imports this package for loading, cleaning, benchmarking, clustering and figures. The analysis and all of the report's text are in the notebook, not here.

> Report will be published after it is graded for the class

This library was written with AI assistance under the author's direction, as disclosed in the report.

## Layout

| Module | What it holds |
|---|---|
| `config` | every setting: grid, cleaning rules, query count, timing protocol |
| `cache` | on-disk cache, stamped with the settings that produced each entry |
| `allen_api` | downloads from the Allen Institute |
| `atlas` | structure labels and the structure tree |
| `ish` | the ISH expression matrix |
| `cleaning` | which experiments and voxels are kept, with an attrition table |
| `representation` | unit-length search vectors (log, z-score, centring) and PCA |
| `queries` | the fixed query set |
| `timing` | one timing protocol for every index |
| `baseline` | exact search and the cached exact answers |
| `metrics` | recall, nDCG, MRR |
| `anatomy` | Wu-Palmer scoring of neighbour lists against atlas labels |
| `indexes` | search-index adapters (FAISS factory strings, KD-tree) |
| `harness` | `IndexSpec`, `Benchmark` and the results table |
| `workspace` | `IshWorkspace`: one entry point that builds and caches all of the above |
| `merfish`, `merfish_plots` | the same pipeline for MERFISH cells (`MerfishWorkspace`) |
| `clustering` | neighbour graphs, Ward, HDBSCAN, greedy modularity, Louvain, and cluster scoring |
| `tradeoff`, `plots` | recall / speed / memory comparisons and the report's figures |
| `progress` | `agea.show_progress()` switches progress lines on |
| `build` | `python -m agea.build` builds and checks every cached ISH artifact |

Docstrings cite decision numbers (for example D79 or M12). These refer to the project's decision log, which is not part of this repository.

## Setup

Python 3.12.

    pip install -r requirements.txt

## Data

Nothing is stored in this repository. The package expects two folders beside `agea/`:

    explore/    raw inputs, only ever read
    cache/      derived files, written by the package

- **ISH.** When the raw files are missing, the loader downloads the experiment list, each experiment's expression grid, the annotation volume and the structure tree from the Allen Brain Atlas API, and saves them under `explore/`.
- **MERFISH.** Not downloaded. It needs the expression matrix `C57BL6J-638850-raw.h5ad` from the Allen Brain Cell Atlas under `explore/data/abc_atlas/expression_matrices/MERFISH-C57BL6J-638850/20230830/`, and a table of cells with atlas coordinates and labels at `explore/out_merfish/cells_grid.parquet`. That table was built during the project's exploration stage from the Allen cell metadata; this library does not build it.

## Use

    import agea
    from agea import Config, IshWorkspace, IndexSpec

    agea.show_progress()
    workspace = IshWorkspace(Config())        # cleans, builds vectors, queries and exact answers; caches each step
    bench = workspace.benchmark()
    rows = bench.run(IndexSpec("HNSW16", "graph", "HNSW16", search_grid=({"efSearch": 128},)))

    from agea.clustering import NeighborGraph, louvain_labels
    from agea.indexes import FaissIndex

    graph = NeighborGraph.from_index(FaissIndex("HNSW16"), workspace.vectors, 20, {"efSearch": 128})
    labels = louvain_labels(graph, resolution=1.0, seed=0)

`MerfishWorkspace` in `agea.merfish` offers the same `benchmark()` for the cell atlas.

## Tests

    python -m unittest discover -s tests -v

The tests use small synthetic data and do not need the atlas files.
