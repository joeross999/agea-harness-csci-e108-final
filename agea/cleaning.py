"""Data cleaning: decide which experiments and voxels enter the analysis.

The rules run in a fixed order and each one records what it removed, so the
report can show an attrition table and a map of the dropped voxels:

    1. one experiment per gene      keep the best-covered replicate
    2. voxel coverage               drop voxels missing in too many experiments
    3. uninformative voxels         drop voxels labelled only at a coarse depth
    4. experiment coverage          drop experiments missing too much of the brain

Nothing is deleted. The result is a `CleanIndex`: two lists of kept rows plus
the bookkeeping needed to map between index spaces.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cache import CacheEntry
from .config import CleaningRules
from .ish import IshDataset

# Per-voxel outcome codes, used for the dropped-voxel map.
VOXEL_KEPT = 0
VOXEL_LOW_COVERAGE = 1
VOXEL_UNINFORMATIVE = 2
VOXEL_BOTH = 3
VOXEL_STATUS_LABELS = {
    VOXEL_KEPT: "kept",
    VOXEL_LOW_COVERAGE: "dropped: low coverage",
    VOXEL_UNINFORMATIVE: "dropped: uninformative label",
    VOXEL_BOTH: "dropped: both",
}


@dataclass
class CleanIndex:
    """Which experiments and voxels survive cleaning."""

    experiment_rows: np.ndarray      # rows of the raw matrix that are kept
    voxel_rows: np.ndarray           # brain rows that are kept
    voxel_status: np.ndarray         # one VOXEL_* code per brain voxel
    voxel_missing: np.ndarray        # per brain voxel: share of kept genes with no data
    experiment_missing: np.ndarray   # per raw experiment: share of kept voxels with no data
    best_replicate: np.ndarray       # per raw experiment: True if it is its gene's kept replicate
    attrition: pd.DataFrame          # one row per rule: what was left after it
    dropped_experiments: pd.DataFrame

    @property
    def n_experiments(self) -> int:
        return len(self.experiment_rows)

    @property
    def n_voxels(self) -> int:
        return len(self.voxel_rows)

    def clean_row_of(self, brain_rows) -> np.ndarray:
        """Clean row of each brain row, or -1 where the voxel was dropped."""
        lookup = np.full(len(self.voxel_status), -1, dtype=np.int64)
        lookup[self.voxel_rows] = np.arange(self.n_voxels)
        return lookup[np.asarray(brain_rows)]

    def brain_row_of(self, clean_rows) -> np.ndarray:
        """Brain row of each clean row."""
        return self.voxel_rows[np.asarray(clean_rows)]

    def voxel_status_counts(self) -> pd.Series:
        """How many brain voxels were kept or dropped, by reason."""
        counts = np.bincount(self.voxel_status, minlength=len(VOXEL_STATUS_LABELS))
        return pd.Series(counts, index=list(VOXEL_STATUS_LABELS.values()), name="voxels")

    def experiment_threshold_table(self, thresholds=(0.05, 0.10, 0.20, 0.30, 0.50)) -> pd.DataFrame:
        """How many experiments each candidate coverage threshold would drop.

        Counted among the experiments that survive the replicate rule, with
        missingness measured over the kept voxels. Use it to tune
        `CleaningRules.max_experiment_missing`.
        """
        missing = self.experiment_missing[self.best_replicate]
        return pd.DataFrame(
            {
                "max_experiment_missing": thresholds,
                "experiments_dropped": [int((missing > t).sum()) for t in thresholds],
                "experiments_kept": [int((missing <= t).sum()) for t in thresholds],
            }
        )

    def save(self, entry: CacheEntry) -> None:
        for name in ("experiment_rows", "voxel_rows", "voxel_status", "voxel_missing",
                     "experiment_missing", "best_replicate"):
            entry.save_array(name, getattr(self, name))
        entry.save_table("attrition", self.attrition)
        entry.save_table("dropped_experiments", self.dropped_experiments)
        entry.commit(n_experiments=self.n_experiments, n_voxels=self.n_voxels)

    @classmethod
    def load(cls, entry: CacheEntry) -> "CleanIndex":
        arrays = {
            name: entry.load_array(name)
            for name in ("experiment_rows", "voxel_rows", "voxel_status", "voxel_missing",
                         "experiment_missing", "best_replicate")
        }
        return cls(
            attrition=entry.load_table("attrition"),
            dropped_experiments=entry.load_table("dropped_experiments"),
            **arrays,
        )


class Cleaner:
    """Applies `CleaningRules` to an `IshDataset` and reports what each rule removed."""

    def __init__(self, dataset: IshDataset, rules: CleaningRules):
        self.dataset = dataset
        self.rules = rules

    def run(self) -> CleanIndex:
        rules = self.rules
        missing = self.dataset.missing_mask()
        experiments = self.dataset.experiments
        keep_experiment = np.ones(missing.shape[0], dtype=bool)
        keep_voxel = np.ones(missing.shape[1], dtype=bool)
        steps: list[dict] = []
        dropped: list[pd.DataFrame] = []

        def record(rule: str, setting: str) -> None:
            kept = missing[np.ix_(keep_experiment, keep_voxel)]
            steps.append(
                {
                    "rule": rule,
                    "setting": setting,
                    "experiments": int(keep_experiment.sum()),
                    "voxels": int(keep_voxel.sum()),
                    "missing_percent": round(100.0 * float(kept.mean()), 2),
                }
            )

        record("raw data", "")

        # 1. One experiment per gene: the replicate with the fewest missing voxels.
        best_replicate = np.ones(len(experiments), dtype=bool)
        if rules.one_experiment_per_gene:
            best_replicate = self._best_replicate(experiments, missing.sum(axis=1))
            dropped.append(self._dropped(~best_replicate, "replicate of a better-covered experiment"))
            keep_experiment &= best_replicate
        record("one experiment per gene", "best covered" if rules.one_experiment_per_gene else "off")

        # 2. Voxel coverage, measured over the experiments kept so far.
        voxel_missing = missing[keep_experiment].mean(axis=0)
        low_coverage = np.zeros(missing.shape[1], dtype=bool)
        if rules.max_voxel_missing is not None:
            low_coverage = voxel_missing > rules.max_voxel_missing
            keep_voxel &= ~low_coverage
        record("voxel coverage", self._describe(rules.max_voxel_missing, "missing in more than"))

        # 3. Voxels whose only label is too coarse to evaluate against.
        uninformative = np.zeros(missing.shape[1], dtype=bool)
        if rules.drop_uninformative:
            depth = self.dataset.atlas.voxels["depth"].to_numpy()
            uninformative = depth <= rules.uninformative_max_depth
            keep_voxel &= ~uninformative
        record(
            "uninformative voxels",
            f"label depth <= {rules.uninformative_max_depth}" if rules.drop_uninformative else "off",
        )

        # 4. Experiment coverage, measured over the voxels that are left.
        experiment_missing = missing[:, keep_voxel].mean(axis=1)
        if rules.max_experiment_missing is not None:
            low_experiment = keep_experiment & (experiment_missing > rules.max_experiment_missing)
            dropped.append(self._dropped(low_experiment, "low coverage", experiment_missing))
            keep_experiment &= ~low_experiment
        record("experiment coverage", self._describe(rules.max_experiment_missing, "missing in more than"))

        voxel_status = low_coverage * VOXEL_LOW_COVERAGE + uninformative * VOXEL_UNINFORMATIVE
        return CleanIndex(
            experiment_rows=np.flatnonzero(keep_experiment),
            voxel_rows=np.flatnonzero(keep_voxel),
            voxel_status=voxel_status.astype(np.int8),
            voxel_missing=voxel_missing.astype(np.float32),
            experiment_missing=experiment_missing.astype(np.float32),
            best_replicate=best_replicate,
            attrition=pd.DataFrame(steps),
            dropped_experiments=pd.concat(dropped, ignore_index=True) if dropped else self._dropped(
                np.zeros(len(experiments), dtype=bool), ""),
        )

    @staticmethod
    def _best_replicate(experiments: pd.DataFrame, missing_count: np.ndarray) -> np.ndarray:
        """True for the one experiment per gene with the fewest missing voxels.

        Ties go to the lower experiment id, so the choice is reproducible.
        """
        ranked = experiments.assign(row=np.arange(len(experiments)), n_missing=missing_count)
        ranked = ranked.sort_values(["gene", "n_missing", "experiment_id"])
        best_rows = ranked.drop_duplicates("gene", keep="first")["row"].to_numpy()
        best = np.zeros(len(experiments), dtype=bool)
        best[best_rows] = True
        return best

    def _dropped(self, mask: np.ndarray, reason: str, missing_fraction: np.ndarray | None = None) -> pd.DataFrame:
        """Table of the experiments selected by `mask`, with the reason they were dropped."""
        table = self.dataset.experiments.loc[mask, ["experiment_id", "gene"]].copy()
        table["reason"] = reason
        table["missing_fraction"] = np.nan if missing_fraction is None else missing_fraction[mask]
        return table.reset_index(drop=True)

    @staticmethod
    def _describe(threshold: float | None, prefix: str) -> str:
        return "off" if threshold is None else f"{prefix} {threshold:.0%}"
