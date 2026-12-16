"""Shared helpers for the AGEA at Scale project (CSCI E-108 final project).

Layers, each depending only on the ones listed before it:

    config          settings
    cache           stamped on-disk cache
    allen_api       downloads from the Allen Institute
    atlas           structure labels and the structure tree
    ish             the expression matrix
    cleaning        which experiments and voxels are kept
    representation  unit-vector search vectors and PCA
    queries         the fixed query set
    timing          one timing protocol
    baseline        exact search and the cached reference answers
    metrics         retrieval metrics
    anatomy         scoring neighbour lists against atlas labels
    indexes         search-index adapters
    harness         benchmark harness and results table
    workspace       one entry point that builds and caches all of the above
    tradeoff        recall / speed / memory scores for comparing indexes
    plots           report figures: data preparation and the trade-off
    progress        on/off switch for progress lines (`agea.show_progress()`)
"""
from .config import CleaningRules, Config, GridSpec, NamedSeed
from .harness import Benchmark, IndexSpec, ResultsTable
from .progress import show_progress
from .workspace import IshWorkspace

__all__ = [
    "Benchmark",
    "CleaningRules",
    "Config",
    "GridSpec",
    "IndexSpec",
    "IshWorkspace",
    "NamedSeed",
    "ResultsTable",
    "show_progress",
]
