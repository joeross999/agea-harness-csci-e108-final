"""Build every cached ISH artifact and check each step.

Run from the project root:

    python -m agea.build                 build with the cleaning rules in Config
    python -m agea.build --max-voxel-missing 0.75 --max-experiment-missing 0.3
    python -m agea.build --keep-uninformative
    python -m agea.build --no-cleaning   uncleaned data, to compare with explore/agea_bench.csv

Each combination of cleaning settings gets its own cache entries, so builds
with different settings sit side by side and never overwrite one another.

Each step prints what it produced and the check it passed. Figures for the
data-preparation section are written to cache/figures/.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")  # write figures to files; never open a window

import numpy as np
import pandas as pd

from . import metrics, plots
from .baseline import ExactSearch
from .config import CleaningRules, Config
from .harness import IndexSpec
from .workspace import IshWorkspace

# Counts printed by the submitted proposal; the loaders must reproduce them.
EXPECTED_RAW = {"experiments": 4345, "genes": 4082, "brain_voxels": 62529, "structure_ids": 649,
                "uninformative_voxels": 5573}

# Index settings of the earlier exploration run (explore/agea_bench.csv), used as a smoke test.
SMOKE_PCA = 50
SMOKE_SPECS = (
    IndexSpec("Flat", "flat", "Flat"),
    IndexSpec("HNSW32", "graph", "HNSW32", search_grid=({"efSearch": 8}, {"efSearch": 32}, {"efSearch": 128})),
    IndexSpec("IVF512,PQ10", "quantization", "IVF512,PQ10", search_grid=({"nprobe": 1}, {"nprobe": 16})),
    IndexSpec("IVF512,PQ10,RFlat", "composite", "IVF512,PQ10,RFlat",
              search_grid=({"nprobe": 16, "k_factor_rf": 1}, {"nprobe": 16, "k_factor_rf": 4})),
)


def step(title: str) -> float:
    print(f"\n=== {title} ===", flush=True)
    return time.perf_counter()


def done(start: float) -> None:
    print(f"    ({time.perf_counter() - start:.1f} s)", flush=True)


def check(condition: bool, message: str) -> None:
    print(f"    [{'ok' if condition else 'FAILED'}] {message}", flush=True)
    if not condition:
        raise SystemExit(f"check failed: {message}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-cleaning", action="store_true", help="keep every experiment and voxel")
    parser.add_argument("--max-voxel-missing", type=float, default=None,
                        help="override the voxel coverage threshold (a fraction, e.g. 0.75)")
    parser.add_argument("--max-experiment-missing", type=float, default=None,
                        help="override the experiment coverage threshold (a fraction, e.g. 0.2)")
    parser.add_argument("--keep-uninformative", action="store_true",
                        help="keep voxels whose atlas label is too coarse to score against")
    parser.add_argument("--skip-smoke", action="store_true", help="skip the index smoke test")
    return parser.parse_args()


def make_config(arguments: argparse.Namespace) -> Config:
    """The default settings with any command-line overrides of the cleaning rules applied."""
    config = Config()
    if arguments.no_cleaning:
        # A shallower neighbour list and a separate cache folder keep this check small.
        return replace(config, cleaning=CleaningRules.none(), baseline_depth=100,
                       cache_dir=config.cache_dir / "uncleaned")

    overrides: dict = {}
    if arguments.max_voxel_missing is not None:
        overrides["max_voxel_missing"] = arguments.max_voxel_missing
    if arguments.max_experiment_missing is not None:
        overrides["max_experiment_missing"] = arguments.max_experiment_missing
    if arguments.keep_uninformative:
        overrides["drop_uninformative"] = False
    return replace(config, cleaning=replace(config.cleaning, **overrides))


def main() -> None:
    arguments = parse_arguments()
    workspace = IshWorkspace(make_config(arguments))
    config = workspace.config
    pd.set_option("display.width", 200, "display.max_columns", 30)

    start = step("1. Raw data")
    voxels, experiments = workspace.atlas.voxels, workspace.dataset.experiments
    found = {
        "experiments": len(experiments),
        "genes": experiments["gene"].nunique(),
        "brain_voxels": workspace.atlas.n_brain_voxels,
        "structure_ids": voxels["structure_id"].nunique(),
        "uninformative_voxels": int((voxels["depth"] <= config.cleaning.uninformative_max_depth).sum()),
    }
    print(f"    {found}")
    check(found == EXPECTED_RAW, "counts match the submitted proposal")
    done(start)

    start = step("2. Cleaning")
    clean = workspace.clean
    print(clean.attrition.to_string(index=False))
    print("\n    brain voxels by outcome:")
    print(clean.voxel_status_counts().to_string())
    print("\n    experiments each coverage threshold would drop (after the replicate rule):")
    print(clean.experiment_threshold_table().to_string(index=False))
    reasons = clean.dropped_experiments["reason"].value_counts()
    print(f"\n    experiments dropped, by reason: {reasons.to_dict()}")
    check(clean.n_experiments > 0 and clean.n_voxels > 0, "cleaning leaves data to work with")
    figure_folder = config.cache_dir / "figures"
    figure_folder.mkdir(parents=True, exist_ok=True)
    plots.plot_dropped_voxels(workspace.atlas, clean).savefig(figure_folder / "dropped_voxels.png", dpi=150)
    plots.plot_experiment_coverage(clean, config.cleaning.max_experiment_missing).savefig(
        figure_folder / "experiment_coverage.png", dpi=150)
    print(f"    figures written to {figure_folder}")
    done(start)

    start = step("3. Search vectors")
    vectors = workspace.vectors
    print(f"    {vectors.name}: {vectors.n:,} voxels x {vectors.d:,} genes, "
          f"{vectors.vectors.nbytes / 1e9:.2f} GB")
    check(vectors.vectors.shape == (clean.n_voxels, clean.n_experiments), "one row per cleaned voxel")
    done(start)

    start = step("4. Query set")
    queries = workspace.queries
    print(queries.named()[["named", "clean_row", "x", "y", "z", "acronym", "hemisphere", "interior"]]
          .to_string(index=False))
    check(len(queries) == config.n_queries and len(np.unique(queries.rows)) == config.n_queries,
          f"{config.n_queries} distinct queries")
    done(start)

    start = step("5. Exact baseline (truth)")
    truth = workspace.truth
    print(f"    neighbour lists {truth.neighbors.ids.shape}, query similarity rows {truth.query_similarity.shape}")
    timing = truth.timing
    print(f"    flat search at build: {timing['seconds_per_1000_queries']:.3f} s per 1,000 queries "
          f"({timing['n_queries']:,} queries, {timing['repeats']} repeats, {timing['threads']} threads); "
          f"single query {timing['latency_ms_median']:.1f} ms median, {timing['latency_ms_p95']:.1f} ms p95")
    validate_truth(workspace)
    done(start)

    start = step("6. Spatial and random neighbour lists; anatomy scores of the exact neighbours")
    k = max(config.k_values)
    all_rows = np.arange(clean.n_voxels)
    table = workspace.anatomy.compare(
        {"expression": truth.neighbors.ids, "spatial": workspace.spatial.ids, "random": workspace.random},
        all_rows, k)
    print(f"    capped precision@{k}, mean over structures (all cleaned voxels as queries):")
    print(table.round(3).to_string())
    done(start)

    if not arguments.skip_smoke:
        start = step(f"7. Harness smoke test on PCA-{SMOKE_PCA}")
        bench = workspace.benchmark(SMOKE_PCA)
        print(f"    PCA-{SMOKE_PCA} keeps {workspace.pca.variance_explained(SMOKE_PCA):.1%} of the variance")
        frames = [bench.run(spec) for spec in SMOKE_SPECS]
        columns = ["label", "search_params", "recall@10", "reference_recall@10", "recall@100", "ndcg@10",
                   "memory_mb", "seconds_per_1000_queries", "latency_ms_median"]
        result = pd.concat(frames, ignore_index=True)
        print(result[columns].round(4).to_string(index=False))
        flat_row = result[result["label"] == "Flat"].iloc[0]
        check(flat_row["reference_recall@10"] > 0.999, "flat search reproduces the reference")
        print("    earlier uncleaned run for comparison: flat PCA-50 recall@10 0.616; HNSW32 0.993-1.000 "
              "and IVF-PQ 0.714-0.855 against the reference; about 1.000 after a 4x re-rank")
        done(start)

    print(f"\nAll steps passed. Cache: {workspace.store.root}")


def validate_truth(workspace: IshWorkspace) -> None:
    """The checks the plan requires before anything depends on the baseline."""
    truth, vectors, config = workspace.truth, workspace.vectors, workspace.config
    matrix = vectors.vectors
    rng = np.random.default_rng(0)

    # A direct matrix product must give the same nearest neighbours.
    sample = rng.choice(vectors.n, size=20, replace=False)
    similarity = matrix[sample] @ matrix.T
    similarity[np.arange(len(sample)), sample] = -np.inf
    direct = np.argsort(-similarity, axis=1)[:, :10]
    agreement = metrics.recall_at_k(direct, truth.neighbors.ids[sample], 10).mean()
    check(agreement > 0.999, f"direct matrix product agrees with the stored neighbours ({agreement:.4f})")

    # Stored similarities are sorted and the query is not in its own list.
    scores = truth.neighbors.scores[sample]
    check(bool(np.all(np.diff(scores, axis=1) <= 1e-6)), "neighbour lists are sorted best first")
    check(not bool((truth.neighbors.ids[sample] == sample[:, None]).any()), "no query appears in its own list")

    # A fresh flat index scored against the stored answers must be perfect at every k.
    query_rows = workspace.queries.rows
    fresh = ExactSearch(vectors).neighbors(query_rows, max(config.k_values))
    for k in config.k_values:
        recall = metrics.recall_at_k(fresh.ids, truth.for_queries().ids, k).mean()
        check(recall > 0.999, f"fresh flat search recall@{k} = {recall:.4f}")

    # The full similarity rows agree with the stored neighbour similarities.
    row_values = np.take_along_axis(truth.query_similarity, truth.for_queries().ids[:, :10].astype(np.int64), axis=1)
    gap = float(np.abs(row_values - truth.for_queries().scores[:, :10]).max())
    check(gap < 1e-4, f"similarity rows match neighbour similarities (largest gap {gap:.1e})")


if __name__ == "__main__":
    main()
