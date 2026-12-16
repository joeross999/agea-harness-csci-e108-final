"""Scores for placing benchmark results on the course's recall / speed / memory triangle.

The course frames every similarity index as a trade-off among three goals,
drawn as a triangle with one goal at each corner (lesson 8, slides 16-17;
lesson 9, slide 26): high recall, low computation and low memory. Generally
an index can have two of the three.

`TradeoffTriangle` takes rows of a results table that the harness has
already measured and gives each row three scores from 0 to 1:

    accuracy   recall@100 by default; higher is better
    speed      median single-query latency by default; lower is better, log scale
    memory     size of the written index; lower is better, log scale

Each score is rescaled across the rows being compared: 1 is the best row on
that axis and 0 the worst. Scores are therefore relative, and adding or
removing an index moves the others. Speed and memory use a log scale because
they span orders of magnitude across indexes.

The accuracy axis can instead be given a fixed floor, the score of a chance
result (for example random neighbour lists): 0 is then chance and 1 the best
row. Use it for a measure on which every index sits close together, such as
the Wu-Palmer label score, where stretching a 0.001 spread to the full axis
would invent differences.

Which rows are compared. An index can be shown with every query-time setting
it was run at (`labels`), at one setting picked by a rule (`points`), or at a
setting named by hand (`settings`, which always wins). The rule picks the
fastest setting whose accuracy is within `tolerance` of the index's best:
settings do not change an index's size, so the fastest is the cheapest, and
the tolerance stops a tiny gain in accuracy from buying a large cost.

Settings that cannot fill the result list are unfair to their index (see
`cannot_fill`). By default they are dropped; they can instead be kept and
drawn hollow, or kept as they are.

Flat, the exact search, is left out unless asked for: as a point, scored like
any other row, or as a reference line, which is drawn but scores nothing, so
it moves no other point.

A point's place in the triangle shows the mix of its three scores, which is
the corner it leans toward. The mix alone cannot tell a good index from a
poor one (0.9 on every axis and 0.1 on every axis both sit at the centre), so
the average of the three scores is kept too and drawn as marker size.

A row is "beaten" when another row is at least as good on all three scores
and better on at least one. Score differences smaller than `tie` count as
ties. Without that, the few MB that separate Flat, IVF-Flat and HNSW (under
1% of their size, since all three store the full vectors) would decide, and
HNSW could never beat the others.

The bar and rank charts show any result columns, and derived ones that
`add_derived_columns` appends (speed-up over Flat, misses per 1,000
results, stored bytes per item, share of the data scanned, candidates
re-scored, build time). `triangle_for` chooses their rows by the same
rules as the triangle. `tied_ranks` ranks indexes on one measure, with
values within a tolerance sharing a rank. Two tables come from the same
rows and draw nothing: `operating_points` (the fastest setting that reaches
each accuracy target) and `summary_table` (one row per index at its chosen
setting).

No index is built or searched here: everything comes from the table.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable

import numpy as np
import pandas as pd

FLAT_FAMILY = "flat"

# One built index: rows that share these differ only in their query-time settings.
SWEEP_KEY = ["database", "label", "build_params"]

AXES = ("accuracy", "speed", "memory")
HIGHER_IS_BETTER = {"accuracy": True, "speed": False, "memory": False}
LOG_SCALE = {"accuracy": False, "speed": True, "memory": True}

# Where each goal sits, as on the course slide: low memory at the top,
# low computation bottom left, high recall bottom right.
CORNERS = {
    "accuracy": (1.0, 0.0),
    "speed": (0.0, 0.0),
    "memory": (0.5, math.sqrt(3) / 2),
}

# Score differences below this count as ties when deciding whether one row beats another.
DEFAULT_TIE = 0.01
# How far below an index's best accuracy the rule for `points` may go to pick a cheaper setting.
DEFAULT_TOLERANCE = 0.01

UNFAIR_CHOICES = ("drop", "hollow", "keep")
FLAT_CHOICES = ("off", "line", "point")


def check_choice(name: str, value, allowed: Iterable) -> None:
    """Raise a clear error when an option is not one of its allowed values."""
    if value not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)}, not {value!r}")


def rescale(values: pd.Series, higher_is_better: bool, log_scale: bool) -> pd.Series:
    """Map values onto 0 (the worst row) to 1 (the best row).

    When every row has the same value the axis cannot separate them, and
    every row scores 1.
    """
    values = values.astype(float)
    if log_scale:
        if (values <= 0).any():
            raise ValueError("a log-scaled column must be positive")
        values = np.log10(values)
    low, high = values.min(), values.max()
    if high == low:
        return pd.Series(1.0, index=values.index)
    score = (values - low) / (high - low)
    return score if higher_is_better else 1.0 - score


def rescale_from_floor(values: pd.Series, floor: float) -> pd.Series:
    """Map values onto 0 at `floor` (the chance level) to 1 at the best row.

    Unlike `rescale`, a small spread between rows stays small. A row below
    the floor scores 0, so every score stays between 0 and 1.
    """
    values = values.astype(float)
    best = values.max()
    if best <= floor:
        raise ValueError(f"every row is at or below the floor {floor}")
    return ((values - floor) / (best - floor)).clip(lower=0.0)


def beaten(scores: pd.DataFrame, tie: float = 0.0) -> pd.Series:
    """True for each row that another row beats: at least as good on every column and better on one.

    Higher is better in every column. Differences of `tie` or less count as
    ties. The rows no other row beats form the frontier.
    """
    values = scores.to_numpy(dtype=float)
    result = np.zeros(len(values), dtype=bool)
    for row, own in enumerate(values):
        as_good = (values >= own - tie).all(axis=1)
        better = (values > own + tie).any(axis=1)
        result[row] = (as_good & better).any()
    return pd.Series(result, index=scores.index)


def search_settings(text) -> dict:
    """A row's query-time settings, read from its JSON text (empty when there are none)."""
    if not isinstance(text, str) or not text:
        return {}
    return json.loads(text)


def k_of(column: str) -> int | None:
    """The k of a metric column such as "recall@100", or None for a metric without one ("mrr")."""
    match = re.search(r"@(\d+)$", column)
    return int(match.group(1)) if match else None


def cannot_fill(settings: dict, factory: str, n: float, k: int | None) -> bool:
    """True when a query-time setting cannot fill a list of k results, so its recall@k understates the index.

    HNSW keeps a candidate list of `efSearch` items, so efSearch below k cannot
    return k good answers. IVF searches `nprobe` of its lists, which hold
    n / nlist items each on average (nlist from the factory string, as in
    IVF1024); nprobe lists holding fewer than k items in all cannot fill the
    list. The IVF test is on average: some lists hold more, some fewer.
    """
    if k is None:
        return False
    if "efSearch" in settings and settings["efSearch"] < k:
        return True
    lists = re.search(r"IVF(\d+)", str(factory))
    if "nprobe" in settings and lists:
        return settings["nprobe"] * float(n) / int(lists.group(1)) < k
    return False


# Derived columns that `add_derived_columns` appends, with the plain name and unit a figure shows.
DERIVED_COLUMNS = {
    "speed_up": "speed-up over Flat (times, derived)",
    "misses_per_1000": "misses per 1,000 results (derived)",
    "stored_bytes": "stored bytes per item (bytes, derived)",
    "share_scanned": "share of the data scanned (0 to 1, derived)",
    "candidates_rescored": "candidates re-scored per query (derived)",
    "build_seconds": "build time, training plus adding (s, derived)",
}


def add_derived_columns(rows: pd.DataFrame, flat_time: float | None = None, speed: str = "latency_ms_median",
                        accuracy: str = "recall@100") -> pd.DataFrame:
    """A copy of `rows` with the columns of `DERIVED_COLUMNS` appended, so figures and tables can show them.

    speed_up             Flat's time divided by the row's, in the `speed` column. Flat's
                         time is `flat_time`, or else that of the one Flat row in `rows`.
    misses_per_1000      (1 - accuracy) x 1,000, for the `accuracy` column in use
    stored_bytes         bytes stored per item (`stored_bytes`)
    share_scanned        nprobe divided by the number of lists, for IVF indexes
    candidates_rescored  results asked for (search_depth + 1, as the harness
                         searches) x the re-rank factor (`k_factor_rf` or `k_factor`)
    build_seconds        train_seconds + add_seconds

    A value that cannot be derived is left blank (NaN): no Flat time, an index
    with no IVF lists or no re-rank, a factory string not understood, or an
    input column missing. Nothing here fails.
    """
    rows = rows.copy()

    def column(name: str) -> pd.Series:
        if name not in rows.columns:
            return pd.Series(np.nan, index=rows.index)
        return pd.to_numeric(rows[name], errors="coerce")

    def text(name: str) -> pd.Series:
        return rows[name] if name in rows.columns else pd.Series(None, index=rows.index, dtype=object)

    if flat_time is None and "family" in rows.columns and speed in rows.columns:
        flat = rows[rows["family"] == FLAT_FAMILY]
        flat_time = float(flat[speed].iloc[0]) if len(flat) == 1 else None
    settings = text("search_params").map(search_settings)

    rows["speed_up"] = (np.nan if flat_time is None else float(flat_time)) / column(speed)
    rows["misses_per_1000"] = (1.0 - column(accuracy)) * 1000.0
    rows["stored_bytes"] = [stored_bytes(factory, d, family)
                            for factory, d, family in zip(text("factory"), column("d"), text("family"))]
    rows["share_scanned"] = [share_scanned(values, factory) for values, factory in zip(settings, text("factory"))]
    rows["candidates_rescored"] = [candidates_rescored(values, depth + 1)
                                   for values, depth in zip(settings, column("search_depth"))]
    rows["build_seconds"] = column("train_seconds") + column("add_seconds")
    return rows


def stored_bytes(factory, d, family=None) -> float:
    """Bytes stored per item: the stored vector or code only; NaN when the factory string is not understood.

    Read from the FAISS factory string. PQm is m bytes and PQmxb is
    ceil(m x b / 8); PQa+b is a + b (a code and a refining code); LSHb is
    b / 8; Flat is 4 bytes per dimension, so Flat, IVF with Flat storage and
    HNSW on full vectors are 4d. A PCAn (or OPQm_n) before the storage sets
    the dimension to n, so PCA64,Flat and PCA64,HNSW16 are 256. A coarse
    quantizer (IVF1024) adds nothing per item, and a trailing flat re-rank
    (RFlat) adds 4d. KD-tree rows (family "tree") are 8 bytes per dimension
    of their database. Ids, graph links, list centres and matrices are not
    counted.
    """
    try:
        full = dims = float(d)
    except (TypeError, ValueError):
        return math.nan
    if family == "tree":
        return 8 * full
    if not isinstance(factory, str) or not factory:
        return math.nan
    code, extra = None, 0.0
    for part in factory.split(","):
        reduced = re.fullmatch(r"(?:PCA|PCAR|PCAW|PCAWR|OPQ\d+_)(\d+)", part)
        if reduced:
            dims = float(reduced.group(1))
        elif re.fullmatch(r"OPQ\d+", part) or re.fullmatch(r"IVF\d+(?:_HNSW\d+)?", part):
            continue
        elif part == "RFlat":
            extra += 4 * full
        else:
            graph = re.fullmatch(r"HNSW\d+(?:_(.+))?", part)
            code = _code_bytes((graph.group(1) or "Flat") if graph else part, dims)
    return code + extra if code is not None else math.nan


def _code_bytes(code: str, dims: float) -> float:
    """Bytes per item of one FAISS storage code, at `dims` dimensions; NaN when not understood."""
    if code == "Flat":
        return 4 * dims
    product = re.fullmatch(r"PQ(\d+)(?:x(\d+))?", code)
    if product:
        return float(math.ceil(int(product.group(1)) * int(product.group(2) or 8) / 8))
    refined = re.fullmatch(r"PQ(\d+)\+(\d+)", code)
    if refined:
        return float(int(refined.group(1)) + int(refined.group(2)))
    hashed = re.fullmatch(r"LSH(\d*)[rt]*", code)
    if hashed:
        return (int(hashed.group(1)) if hashed.group(1) else dims) / 8
    scalar = {"SQ8": dims, "SQ6": dims * 6 / 8, "SQ4": dims / 2, "SQfp16": 2 * dims}
    return float(scalar.get(code, math.nan))


def share_scanned(settings: dict, factory) -> float:
    """nprobe divided by the number of IVF lists: the share of the data an IVF search scans; NaN otherwise."""
    lists = re.search(r"IVF(\d+)", factory) if isinstance(factory, str) else None
    if lists is None or "nprobe" not in settings:
        return math.nan
    return min(1.0, settings["nprobe"] / int(lists.group(1)))


def candidates_rescored(settings: dict, asked) -> float:
    """Results asked for times the re-rank factor; NaN for an index with no re-rank."""
    factor = settings.get("k_factor_rf", settings.get("k_factor"))
    if factor is None:
        return math.nan
    return float(asked) * factor


def short_name(label: str) -> str:
    """A shorter display name for a FAISS factory string: an OPQ rotation is folded into the code it serves.

    "OPQ32_128,IVF1024,PQ32" becomes "IVF1024,OPQ32", "OPQ32_128,PQ32" becomes
    "OPQ32" and "OPQ128_512,HNSW64_PQ128" becomes "HNSW64_OPQ128". The
    rotation's output size (128) is dropped. Other names are unchanged.
    """
    rotated = re.match(r"OPQ\d+(?:_\d+)?,(.+)$", label)
    if not rotated:
        return label
    shorter, found = re.subn(r"(?<![A-Za-z])PQ(?=\d)", "OPQ", rotated.group(1), count=1)
    return shorter if found else label


def setting_text(settings: dict) -> str:
    """Query-time settings as text: "nprobe 16, k_factor_rf 4", or "" when there are none."""
    return ", ".join(f"{name} {value}" for name, value in settings.items())


# Which way is better, for the result columns the figures know, by the start of the column name.
BETTER = {
    "recall": True, "reference_recall": True, "ndcg": True, "mrr": True, "wu_palmer": True, "speed_up": True,
    "latency": False, "seconds": False, "batch": False, "train": False, "add": False, "build": False,
    "memory": False, "bytes": False, "stored_bytes": False, "misses": False, "share_scanned": False,
    "candidates": False,
}


def higher_is_better(column: str, better: dict[str, bool] | None = None) -> bool:
    """Whether a higher value is better in `column`: from `better` when it names the column, else from `BETTER`."""
    if better and column in better:
        return bool(better[column])
    for start, higher in BETTER.items():
        if column.startswith(start):
            return higher
    raise ValueError(f"which way is better for {column!r} is not known: pass better={{{column!r}: True}} "
                     "when higher is better, or False when lower is")


def tied_ranks(values: pd.Series, higher: bool, tolerance: float = 0.0) -> pd.Series:
    """Rank 1 for the best value (the highest when `higher`); values within `tolerance` of each other share a rank.

    Ranks count the rows ahead, as in sport (1, 1, 3), so a tie does not
    shrink the ranks below it. Groups form from the best value down: each
    value joins the current group when it is within `tolerance` of the
    group's first value, and starts a new group otherwise. `tolerance` is in
    the column's own units. A missing value gets no rank (NaN).
    """
    ordered = values.dropna().astype(float).sort_values(ascending=not higher, kind="stable")
    ranks = pd.Series(np.nan, index=values.index)
    leader, leader_rank = None, 0
    for position, (index, value) in enumerate(ordered.items(), start=1):
        if leader is None or abs(value - leader) > tolerance:
            leader, leader_rank = value, position
        ranks[index] = leader_rank
    return ranks


class TradeoffTriangle:
    """One comparison of indexes, scored on the recall / speed / memory triangle.

    results   rows of a results table (`ResultsTable.frame`), already measured
    labels    indexes to compare, with all their query-time settings
    points    indexes to compare at one setting each, picked by the rule: the
              fastest fair setting whose accuracy is within `tolerance` of the
              index's best fair setting
    settings  indexes to compare at the setting named, for example
              {"HNSW16": {"efSearch": 128}, "IVF128,Flat": {"nprobe": 8}}
              A setting named here wins over `labels` and `points`.
              With no labels, points or settings, every row is compared.
    accuracy, speed, memory
              the result columns behind the three scores
    accuracy_floor
              None (the default) rescales accuracy from the worst row to the
              best, like speed and memory. A number fixes 0 at that value,
              the chance level, for example 0.271 for the label score of
              random lists at k = 100.
    tie       score differences below this count as ties when deciding
              whether one row beats another
    tolerance how far below an index's best accuracy the rule for `points`
              may go to pick a faster setting (0.01, one point of recall)
    unfair    settings that cannot fill the result list (`cannot_fill`):
              "drop" them (the default), keep them to be drawn "hollow", or
              "keep" them to be drawn like any other row. A setting named in
              `settings` is never dropped; it is drawn hollow if unfair.
    flat      "off" (the default): Flat is not shown and need not be in the
              results. "point": Flat is a row, scored like the others.
              "line": Flat is drawn as a reference line and scores nothing,
              so it moves no score and no axis limit.

    `table` holds one row per point, Flat first when it is a point and each
    index's settings in increasing order: the identity columns, the three raw
    values, the three scores, their average, the point's x and y in the
    triangle, `choice` (how the row's setting was picked: "all", "rule" or
    "named"), `unfair` (see `cannot_fill`) and `beaten`.

    `rows` holds the same rows with every result column, in the same order.
    `chosen` gives the setting picked for each index shown at one setting,
    ready to pass as `settings` to another triangle. `dropped` holds the
    unfair rows that were left out. `flat_row` is Flat's raw row whenever the
    results hold exactly one, whether or not Flat is shown, so that speed-up
    over Flat can be measured (`flat_time`). `per_index` gives the rows behind
    the bar and rank charts.
    """

    def __init__(self, results: pd.DataFrame, labels: Iterable[str] | None = None,
                 settings: dict[str, dict] | None = None, accuracy: str = "recall@100",
                 speed: str = "latency_ms_median", memory: str = "memory_mb",
                 accuracy_floor: float | None = None, tie: float = DEFAULT_TIE,
                 points: Iterable[str] | None = None, tolerance: float = DEFAULT_TOLERANCE,
                 unfair: str = "drop", flat: str = "off"):
        check_choice("unfair", unfair, UNFAIR_CHOICES)
        check_choice("flat", flat, FLAT_CHOICES)
        # The result column behind each goal's score.
        self.columns = {"accuracy": accuracy, "speed": speed, "memory": memory}
        self.accuracy_floor = accuracy_floor
        self.tie = tie
        self.tolerance = tolerance
        self.unfair = unfair
        self.flat = flat

        self._check_columns(results)
        flat_rows = results[results["family"] == FLAT_FAMILY]
        if flat != "off":
            if len(flat_rows) != 1:
                raise ValueError(f"flat={flat!r} needs one Flat row (family 'flat') in the results, "
                                 f"found {len(flat_rows)}; pass the rows of one database")
            self._check_values(flat_rows)
        self._flat_rows = flat_rows if len(flat_rows) == 1 else flat_rows.iloc[0:0]
        self.flat_row = self._flat_rows.iloc[0] if len(self._flat_rows) else None

        rows = self._select(results, labels, points, settings or {})
        self._check_values(rows)
        rows["unfair"] = self._unfair(rows)
        rows = self._choose_by_rule(rows)
        rows, self.dropped = self._drop_unfair(rows)
        if flat == "point":
            rows = pd.concat([flat_rows.assign(choice="all", unfair=False), rows])
        if rows.empty:
            raise ValueError("no rows to compare")
        self.rows = self._in_sweep_order(rows.reset_index(drop=True))
        self.table = self._score(self.rows)

    @property
    def ranges(self) -> dict[str, tuple[float, float]]:
        """The raw values that score 0 and 1 on each goal: worst and best, or the floor and best."""
        ranges = {}
        for goal in AXES:
            values = self.table[self.columns[goal]]
            low, high = float(values.min()), float(values.max())
            ranges[goal] = (low, high) if HIGHER_IS_BETTER[goal] else (high, low)
        if self.accuracy_floor is not None:
            ranges["accuracy"] = (float(self.accuracy_floor), ranges["accuracy"][1])
        return ranges

    @property
    def chosen(self) -> dict[str, dict]:
        """The setting of each index shown at one setting, by rule or by name, as {label: settings}."""
        picked = self.table[self.table["choice"] != "all"]
        return {label: search_settings(text) for label, text in zip(picked["label"], picked["search_params"])}

    def flat_time(self, given: float | None = None) -> float:
        """Flat's value in the speed column: `given` when passed, else that of the Flat row in the results.

        Speed-up over Flat needs it. Fails with a clear message when neither is there.
        """
        if given is not None:
            return float(given)
        if self.flat_row is None:
            raise ValueError("speed-up over Flat needs Flat's time: include the one Flat row (family 'flat') in "
                             f"the results, or pass flat_time= Flat's {self.columns['speed']}")
        return float(self.flat_row[self.columns["speed"]])

    def per_index(self, flat_time: float | None = None) -> pd.DataFrame:
        """The chosen rows, one per index, with the derived columns appended: the rows of the bar and rank charts.

        Aligned with `table`. `flat_time` gives Flat's time for the speed-up
        when the results hold no Flat row. Fails when an index is shown at
        several settings: pass such indexes in `points` or `settings`.
        """
        repeated = sorted(set(self.table.loc[self.table.duplicated(SWEEP_KEY, keep=False), "label"]))
        if repeated:
            raise ValueError(f"{repeated} are shown at several settings, and this needs one setting per "
                             "index: pass them in `points` or `settings`, not `labels`, or ask for rows='settings'")
        return self.with_derived(flat_time)

    def with_derived(self, flat_time: float | None = None) -> pd.DataFrame:
        """All the chosen rows, every setting shown, with the derived columns appended; aligned with `table`."""
        return self._derived(self.rows, flat_time)

    def flat_values(self, flat_time: float | None = None) -> pd.Series | None:
        """Flat's row with the derived columns, for reference lines; None when the results hold no Flat row."""
        if self.flat_row is None:
            return None
        return self._derived(self._flat_rows, flat_time).iloc[0]

    def _derived(self, rows: pd.DataFrame, flat_time: float | None) -> pd.DataFrame:
        return add_derived_columns(rows, flat_time=self._reference_time(flat_time), speed=self.columns["speed"],
                                   accuracy=self.columns["accuracy"])

    def _reference_time(self, given: float | None) -> float | None:
        """Flat's time when it is known, for derived columns that may be left blank without it."""
        return self.flat_time(given) if given is not None or self.flat_row is not None else None

    def _check_columns(self, results: pd.DataFrame) -> None:
        needed = [*SWEEP_KEY, "family", "factory", "n", "search_params", *self.columns.values()]
        missing = [column for column in needed if column not in results.columns]
        if missing:
            raise ValueError(f"the results have no column {missing}")

    def _select(self, results: pd.DataFrame, labels, points, settings: dict[str, dict]) -> pd.DataFrame:
        """The rows of the indexes asked for, Flat apart, each marked with how its setting is picked."""
        candidates = results[results["family"] != FLAT_FAMILY]
        if labels is None and points is None and not settings:
            return candidates.assign(choice="all")

        labels = [labels] if isinstance(labels, str) else list(labels or [])
        points = [points] if isinstance(points, str) else list(points or [])
        asked = set(labels) | set(points) | set(settings)
        flat_names = sorted(asked & set(results.loc[results["family"] == FLAT_FAMILY, "label"]))
        if flat_names:
            raise ValueError(f"{flat_names} is the Flat row: show it with flat='point' or flat='line'")
        unknown = sorted(asked - set(candidates["label"]))
        if unknown:
            raise ValueError(f"no results for {unknown}")

        rows = self._one_setting(candidates[candidates["label"].isin(asked)], settings)
        choice = rows["label"].map(lambda label: "named" if label in settings else "rule" if label in points else "all")
        return rows.assign(choice=choice)

    @staticmethod
    def _one_setting(rows: pd.DataFrame, settings: dict[str, dict]) -> pd.DataFrame:
        """Keep only the named query-time setting of each index in `settings`."""
        keep = pd.Series(True, index=rows.index)
        for label, wanted in settings.items():
            of_label = rows["label"] == label
            matches = of_label & rows["search_params"].map(lambda text: search_settings(text) == wanted).astype(bool)
            if not matches.any():
                raise ValueError(f"no {label} result with settings {wanted}")
            keep &= ~of_label | matches
        return rows[keep]

    def _check_values(self, rows: pd.DataFrame) -> None:
        """Every chosen row needs a value in the three columns scored."""
        values = rows[list(self.columns.values())]
        empty = [column for column in values.columns if values[column].isna().any()]
        if empty:
            raise ValueError(f"some chosen rows have no value for {empty}")

    def _unfair(self, rows: pd.DataFrame) -> pd.Series:
        """True for rows whose setting cannot fill the result list of the accuracy column's k."""
        k = k_of(self.columns["accuracy"])
        unfair = [cannot_fill(search_settings(text), factory, n, k)
                  for text, factory, n in zip(rows["search_params"], rows["factory"], rows["n"])]
        return pd.Series(unfair, index=rows.index, dtype=bool)

    def _choose_by_rule(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Keep one row for each index in `points`: the fastest setting within `tolerance` of its best.

        Only fair settings are considered, unless an index has none.
        Ties on speed go to the more accurate setting.
        """
        accuracy, speed = self.columns["accuracy"], self.columns["speed"]
        keep = rows["choice"] != "rule"
        for _, index_rows in rows[~keep].groupby(SWEEP_KEY, sort=False, dropna=False):
            fair = index_rows[~index_rows["unfair"]]
            pool = fair if len(fair) else index_rows
            close = pool[pool[accuracy] >= pool[accuracy].max() - self.tolerance]
            keep[close.sort_values([speed, accuracy], ascending=[True, False]).index[0]] = True
        return rows[keep]

    def _drop_unfair(self, rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """With unfair="drop", split off the unfair rows not named in `settings`: (kept, dropped)."""
        if self.unfair != "drop":
            return rows, rows.iloc[0:0]
        drop = rows["unfair"] & (rows["choice"] != "named")
        lost = sorted(set(rows["label"]) - set(rows.loc[~drop, "label"]))
        if lost:
            raise ValueError(f"no setting of {lost} can fill the top {k_of(self.columns['accuracy'])}: "
                             "pass unfair='hollow', or name a setting in `settings`")
        return rows[~drop], rows[drop]

    def _score(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Three scores per row, their average, and the row's place in the triangle."""
        settings = rows["search_params"].map(search_settings)
        table = rows[[*SWEEP_KEY, "family", "search_params", *self.columns.values(), "choice"]].copy()
        table["setting_name"] = settings.map(lambda values: ", ".join(values))
        table["setting_value"] = settings.map(lambda values: ", ".join(str(value) for value in values.values()))
        table["unfair"] = rows["unfair"].astype(bool)

        for goal in AXES:
            values = rows[self.columns[goal]]
            if goal == "accuracy" and self.accuracy_floor is not None:
                table[f"{goal}_score"] = rescale_from_floor(values, self.accuracy_floor)
            else:
                table[f"{goal}_score"] = rescale(values, HIGHER_IS_BETTER[goal], LOG_SCALE[goal])
        scores = table[[f"{goal}_score" for goal in AXES]]
        total = scores.sum(axis=1)
        table["average_score"] = total / len(AXES)

        # Position: the three corners averaged, each weighted by its score's share
        # of the total. A row that scores 0 everywhere leans nowhere and sits at the centre.
        shares = scores.div(total.where(total > 0), axis=0).fillna(1.0 / len(AXES))
        table["x"] = sum(shares[f"{goal}_score"] * CORNERS[goal][0] for goal in AXES)
        table["y"] = sum(shares[f"{goal}_score"] * CORNERS[goal][1] for goal in AXES)
        table["beaten"] = self._beaten(table)
        return table

    def _beaten(self, table: pd.DataFrame) -> pd.Series:
        """True for rows that another row beats on all three scores, with `tie`.

        Flat is never marked beaten, since it is the reference every index is judged against.
        """
        result = beaten(table[[f"{goal}_score" for goal in AXES]], self.tie)
        return result & (table["family"] != FLAT_FAMILY)

    @staticmethod
    def _in_sweep_order(rows: pd.DataFrame) -> pd.DataFrame:
        """Flat first, then each built index with its rows in increasing order of their settings."""
        settings = rows["search_params"].map(search_settings)

        def sort_key(position: int) -> tuple:
            row = rows.iloc[position]
            index_key = tuple(str(row[column]) for column in SWEEP_KEY)
            return row["family"] != FLAT_FAMILY, index_key, tuple(settings.iloc[position].values())

        order = sorted(range(len(rows)), key=sort_key)
        return rows.iloc[order].reset_index(drop=True)


# How a chart or table chooses its rows: one per index at its chosen setting
# (the `points` rule, with `settings` winning), or every setting that can fill the list.
ROW_MODES = ("chosen", "settings")


def triangle_for(source, indexes: Iterable[str] | None = None, rows: str = "chosen",
                 **options) -> TradeoffTriangle | None:
    """The triangle behind a bar chart, rank chart or table, so they all choose rows by the same rules.

    source    result rows (`ResultsTable.frame`), or a TradeoffTriangle, used as it is
    indexes   labels to show (default: every index in the rows except Flat).
              Labels with no rows are skipped quietly, as KD-tree rows not yet run.
    rows      "chosen": each index at one setting, as `points` picks it (D54),
              with any `settings` entry winning. "settings": every setting
              that can fill the list (D53), as `labels` gives them.
    options   other arguments of `TradeoffTriangle`: settings, flat, accuracy, unfair, tolerance...

    Returns None when none of the indexes has rows.
    """
    if isinstance(source, TradeoffTriangle):
        return source
    check_choice("rows", rows, ROW_MODES)
    available = list(dict.fromkeys(source.loc[source["family"] != FLAT_FAMILY, "label"]))
    if indexes is None:
        labels = available
    else:
        wanted = [indexes] if isinstance(indexes, str) else list(indexes)
        labels = [label for label in wanted if label in available]
    if not labels:
        return None
    picked = {"points": labels} if rows == "chosen" else {"labels": labels}
    return TradeoffTriangle(source, **picked, **options)


def operating_points(source, indexes: Iterable[str] | None = None, targets: Iterable[float] = (0.80, 0.90, 0.99),
                     accuracy: str = "recall@100", flat_time: float | None = None,
                     wide: bool = False) -> pd.DataFrame:
    """For each index and target, the fastest setting that can fill the list and reaches the target (V12).

    source    result rows, or a TradeoffTriangle whose rows are the candidates
    indexes   labels to include (default: every index but Flat); those with no rows are skipped
    targets   levels of the `accuracy` column to reach
    flat_time Flat's lookup time for the speed-up, when the rows hold no Flat row

    Only settings that can fill the list are candidates (D53); a tie on time
    goes to the more accurate setting. One row per index and target, with the
    columns label, name (short), target, setting (as text), the accuracy
    reached, lookup time, speed-up over Flat (blank without Flat's time), index
    size and build time. Where no setting reaches a target the row stays, its
    values blank. `wide=True` gives one row per index (label and name as the
    index) with a group of columns per target. Values stay numeric; nothing is
    formatted or drawn.
    """
    triangle = triangle_for(source, indexes, rows="settings", accuracy=accuracy, unfair="hollow")
    # A triangle passed in keeps its own columns.
    names = triangle.columns if triangle is not None else {"accuracy": accuracy, "speed": "latency_ms_median",
                                                           "memory": "memory_mb"}
    accuracy, speed, memory = names["accuracy"], names["speed"], names["memory"]
    columns = ["label", "name", "target", "setting", accuracy, speed, "speed_up", memory, "build_seconds"]
    records = []
    if triangle is not None:
        candidates = triangle.with_derived(flat_time)
        candidates = candidates[~candidates["unfair"]]
        for _, index_rows in triangle.rows.groupby(SWEEP_KEY, sort=False, dropna=False):
            label = index_rows["label"].iloc[0]
            fair = candidates.loc[candidates.index.intersection(index_rows.index)]
            for target in targets:
                record = {"label": label, "name": short_name(label), "target": target}
                reached = fair[fair[accuracy] >= target]
                if len(reached):
                    best = reached.sort_values([speed, accuracy], ascending=[True, False], kind="stable").iloc[0]
                    record["setting"] = setting_text(search_settings(best["search_params"]))
                    record.update({column: best[column] for column in columns[4:]})
                records.append(record)
    table = pd.DataFrame(records, columns=columns)
    for column in columns[4:]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    if not wide or table.empty:
        return table
    by_target = {target: part.drop(columns="target").set_index(["label", "name"])
                 for target, part in table.groupby("target", sort=False)}
    return pd.concat(by_target, axis=1, names=["target", None])


# The columns of the summary table, after the identity columns, when the results hold them.
SUMMARY_COLUMNS = ["recall@1", "recall@10", "recall@100", "ndcg@10", "mrr", "wu_palmer@10", "wu_palmer@100",
                   "memory_mb", "build_seconds", "latency_ms_median", "latency_ms_p95"]


def summary_table(source, indexes: Iterable[str] | None = None, settings: dict[str, dict] | None = None,
                  flat: bool = False, flat_time: float | None = None,
                  sort_by: Iterable[str] = ("family", "memory_mb")) -> pd.DataFrame:
    """One row per index at its chosen setting, the same setting the figures choose (V20).

    source    result rows, or a TradeoffTriangle with one setting per index
    indexes   labels to include (default: every index but Flat); those with no rows are skipped
    settings  {label: settings} to override the chosen setting, as in the figures
    flat      True adds Flat as a row
    sort_by   columns to sort by; family, then index size, by default

    Columns: label, family, name (short), setting (as text), choice (how the
    setting was picked), then `SUMMARY_COLUMNS` and the derived columns of
    `DERIVED_COLUMNS`. A column the results lack is blank. Values stay numeric;
    nothing is formatted or drawn.
    """
    columns = ["label", "family", "name", "setting", "choice",
               *dict.fromkeys([*SUMMARY_COLUMNS, *DERIVED_COLUMNS])]
    triangle = triangle_for(source, indexes, rows="chosen", settings=settings, flat="point" if flat else "off")
    if triangle is None:
        return pd.DataFrame(columns=columns)
    rows = triangle.per_index(flat_time)
    table = pd.DataFrame({
        "label": rows["label"],
        "family": rows["family"],
        "name": rows["label"].map(short_name),
        "setting": rows["search_params"].map(lambda text: setting_text(search_settings(text))),
        "choice": rows["choice"],
    })
    for column in columns[5:]:
        table[column] = pd.to_numeric(rows[column], errors="coerce") if column in rows.columns else np.nan
    return table.sort_values(list(sort_by), kind="stable").reset_index(drop=True)
