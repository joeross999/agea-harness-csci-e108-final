"""Report figures: data preparation, and the recall / speed / memory trade-off.

Colours follow one fixed categorical order (blue, orange, aqua); context that
is not a data series (voxels that were kept, axes, reference lines) is drawn
in neutral greys so the dropped voxels are what the eye lands on.

The trade-off figures are drawn from a `TradeoffTriangle`, which reads rows
the harness already measured; nothing is searched while drawing. How they
are drawn (names, colours, panels, axes, legend) is set by the options of
`TradeoffOptions`, passed as keywords to `plot_tradeoff_triangle` and
`plot_tradeoff_scatter`. `plot_tradeoff_bars` and `plot_tradeoff_ranks`
show one row per index on several measures: sorted bars, and ranks.
"""
from __future__ import annotations

import math
import re
import textwrap
from collections.abc import Iterable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.artist import Artist
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation, Text
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, ScalarFormatter
from matplotlib.transforms import Bbox

from .atlas import Atlas
from .cleaning import (VOXEL_BOTH, VOXEL_KEPT, VOXEL_LOW_COVERAGE, VOXEL_STATUS_LABELS, VOXEL_UNINFORMATIVE,
                       CleanIndex)
from .config import CleaningRules
from .ish import IshDataset
from .tradeoff import (AXES, CORNERS, DERIVED_COLUMNS, FLAT_FAMILY, ROW_MODES, SWEEP_KEY, TradeoffTriangle, beaten,
                       check_choice, higher_is_better, k_of, search_settings, setting_text, short_name, tied_ranks,
                       triangle_for)

INK = "#191919"
INK_SECONDARY = "#666666"
AXIS = "#c2c2c2"
KEPT_GREY = "#dcdcdc"
SERIES = ("#257de0", "#f47230", "#00b894")  # categorical slots 1-3, always in this order

STATUS_COLOURS = {
    VOXEL_KEPT: KEPT_GREY,
    VOXEL_LOW_COVERAGE: SERIES[0],
    VOXEL_UNINFORMATIVE: SERIES[1],
    VOXEL_BOTH: SERIES[2],
}


# The views of the dropped-voxel map: the grid axis each one cuts (its letter and its index in
# `GridSpec.dims`), and the order its planes run in.
DROPPED_VIEWS = {
    "coronal": ("x", 0, "anterior to posterior"),
    "sagittal": ("z", 2, "left to right"),
    "horizontal": ("y", 1, "superior to inferior"),
}
MAX_PANEL_COLUMNS = 5


def plot_dropped_voxels(atlas: Atlas, clean: CleanIndex, n_planes: int = 8, view: str = "coronal",
                        planes: Iterable[int] | None = None):
    """Planes through the brain, each voxel coloured by what cleaning did with it.

    view      "coronal" (front views, the default), "sagittal" (side views,
              anterior on the left, as in `plot_structure_levels`) or
              "horizontal" (top views, anterior on the left, left hemisphere at the top)
    planes    grid indices along the view's axis, drawn in increasing order:
              x for coronal (0 to 66 on the full grid), z for sagittal (0 to 57),
              y for horizontal (0 to 40). None (the default) takes `n_planes`
              planes evenly spaced through the brain, leaving out its two end
              planes; on the working settings that leaves out x = 1 to 7, where
              every low-coverage voxel is (insight P1).
    The legend counts every brain voxel, not only those in the planes shown.
    """
    check_choice("view", view, DROPPED_VIEWS)
    letter, dim, direction = DROPPED_VIEWS[view]
    volume = atlas.volume(clean.voxel_status.astype(np.float32))
    if planes is None:
        along = 2 - dim                                    # the volume's axes are (z, y, x)
        occupied = np.flatnonzero(np.isfinite(volume).any(axis=tuple(a for a in range(3) if a != along)))
        planes = np.linspace(occupied[0], occupied[-1], n_planes + 2)[1:-1].round().astype(int)
    else:
        planes = sorted(int(plane) for plane in planes)
        size = atlas.grid.dims[dim]
        outside = [plane for plane in planes if not 0 <= plane < size]
        if outside or not planes:
            raise ValueError(f"a {view} plane must be between 0 and {size - 1}, got {outside or 'none'}")
    colour_map = ListedColormap([STATUS_COLOURS[code] for code in sorted(STATUS_COLOURS)])

    # Panels of the size the coronal view has always had, scaled to this view's image.
    rows = math.ceil(len(planes) / MAX_PANEL_COLUMNS)
    columns = math.ceil(len(planes) / rows)
    image_rows, image_columns = _plane_image(volume, view, planes[0]).shape
    coronal_rows, coronal_columns = _plane_image(volume, "coronal", 0).shape
    width = max(3.0 * columns * (image_columns / coronal_columns), 7.0)
    legend_columns = len(VOXEL_STATUS_LABELS) if width >= 9.0 else 2
    legend_rows = math.ceil(len(VOXEL_STATUS_LABELS) / legend_columns)
    height = 2.8 * rows * (image_rows / coronal_rows) + 0.336 * (legend_rows - 1)
    figure, axes = plt.subplots(rows, columns, figsize=(width, height), squeeze=False)
    for axis, plane in zip(axes.ravel(), planes):
        axis.imshow(_plane_image(volume, view, plane), cmap=colour_map, vmin=-0.5, vmax=3.5, interpolation="nearest")
        axis.set_title(f"{letter} = {plane} ({plane * atlas.grid.voxel_mm:.1f} mm)", fontsize=9, color=INK_SECONDARY)
        axis.axis("off")
    for axis in axes.ravel()[len(planes):]:
        axis.axis("off")

    counts = clean.voxel_status_counts()
    legend = [
        Patch(facecolor=STATUS_COLOURS[code], label=f"{label} ({counts[label]:,})")
        for code, label in VOXEL_STATUS_LABELS.items()
    ]
    figure.legend(handles=legend, loc="lower center", ncol=legend_columns, frameon=False, fontsize=9,
                  labelcolor=INK)
    figure.suptitle(f"Brain voxels kept and dropped by cleaning, {view} planes ({direction})",
                    fontsize=11, color=INK)
    # The legend and the title keep the room they have in the eight-panel coronal figure.
    figure.tight_layout(rect=(0, 0.336 * legend_rows / height, 1, 1 - 0.28 / height))
    return figure


def _plane_image(volume: np.ndarray, view: str, plane: int) -> np.ndarray:
    """One plane of a (z, y, x) volume as an image, rows top to bottom and columns left to right."""
    if view == "coronal":
        return volume[:, :, plane].T      # rows y (superior first), columns z (left first)
    if view == "sagittal":
        return volume[plane]              # rows y, columns x (anterior first)
    return volume[:, plane, :]            # rows z (left first), columns x (anterior first)


def plot_experiment_coverage(clean: CleanIndex, threshold: float | None, bins: int = 50):
    """Distribution of per-experiment missingness, with the coverage threshold marked."""
    missing = clean.experiment_missing[clean.best_replicate]
    figure, axis = plt.subplots(figsize=(6.5, 3.4))
    axis.hist(missing, bins=bins, color=SERIES[0], edgecolor="white", linewidth=0.6)
    if threshold is not None:
        dropped = int((missing > threshold).sum())
        axis.axvline(threshold, color=INK_SECONDARY, linewidth=1.2, linestyle="--")
        axis.annotate(f"threshold {threshold:.0%}\n{dropped:,} experiments dropped",
                      xy=(threshold, 1.0), xycoords=("data", "axes fraction"),
                      xytext=(6, -6), textcoords="offset points", va="top", fontsize=9, color=INK)
    axis.set_xlabel("share of kept voxels with no measurement, per experiment", color=INK_SECONDARY)
    axis.set_ylabel("experiments", color=INK_SECONDARY)
    axis.set_title("Missing data per experiment (one experiment per gene)", fontsize=11, color=INK, loc="left")
    axis.tick_params(colors=INK_SECONDARY, labelsize=9)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)
    figure.tight_layout()
    return figure


def plot_expression_values(dataset: IshDataset, clean: CleanIndex | None = None, n_experiments: int = 200,
                           seed: int = 0, bins: int = 60, log_counts: bool = False):
    """Histograms of the measured expression energy, raw and after log1p, from a fixed sample of experiments.

    Reads only `n_experiments` rows of the memory-mapped matrix, picked at
    random with `seed`, so the same call draws the same figure in a second
    or two; the whole matrix (272 million values) is never read. Missing
    entries (-1) are left out; zeros are measurements and stay in.

    clean       restrict to the experiments and voxels that cleaning kept
    log_counts  put the counts on a log axis, to show the long tail of raw energy
    """
    rows = np.arange(dataset.expression.shape[0]) if clean is None else np.asarray(clean.experiment_rows)
    sample = np.sort(np.random.default_rng(seed).choice(rows, size=min(n_experiments, len(rows)), replace=False))
    block = np.asarray(dataset.expression[sample], dtype=np.float32)     # reads only the sampled rows
    if clean is not None:
        block = block[:, np.asarray(clean.voxel_rows)]
    values = block[block >= 0]

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
    for axis, (name, data) in zip(axes, (("expression energy, raw", values),
                                         ("log1p(expression energy)", np.log1p(values)))):
        axis.hist(data, bins=bins, color=SERIES[0], edgecolor="white", linewidth=0.5, log=log_counts)
        axis.set_title(name, fontsize=10, color=INK)
        axis.set_xlabel("linear, from 0", fontsize=8, color=INK_SECONDARY)
        _style_plain_axis(axis)
    axes[0].set_ylabel("measured values" + (", log scale" if log_counts else ""), color=INK_SECONDARY)

    kept = " kept by cleaning" if clean is not None else ""
    zeros = float((values == 0).mean()) if len(values) else 0.0
    figure.text(0.01, 0.01, f"{len(values):,} measured values from {len(sample)} experiments{kept}, drawn with "
                f"seed {seed}; missing entries left out; {zeros:.0%} of the values are 0.",
                fontsize=8, color=INK_SECONDARY)
    figure.suptitle(f"Expression energy, raw and log1p, in a sample of {len(sample)} experiments", x=0.01,
                    ha="left", fontsize=11, color=INK)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    return figure


def plot_missing_coverage(clean: CleanIndex, rules: CleaningRules, bins: int = 50, log_counts: bool = False):
    """Missing data per brain voxel and per experiment, with the cleaning thresholds drawn.

    The values are those the cleaning rules were applied to: per brain voxel,
    the share of experiments (one per gene) with no measurement
    (`clean.voxel_missing`); per experiment kept as its gene's replicate, the
    share of the voxels left after the voxel rules with no measurement
    (`clean.experiment_missing[clean.best_replicate]`). A dashed line marks
    `rules.max_voxel_missing` and `rules.max_experiment_missing`, noted with
    how many each drops; what a rule drops is coloured and the rest grey, as
    in the dropped-voxel map. A rule set to None draws no line.

    log_counts  put the counts on a log axis, so a small dropped tail shows
    """
    panels = (
        ("missing share per brain voxel, over one experiment per gene", clean.voxel_missing,
         rules.max_voxel_missing, "voxels"),
        ("missing share per experiment, over the voxels left", clean.experiment_missing[clean.best_replicate],
         rules.max_experiment_missing, "experiments"),
    )
    edges = np.linspace(0.0, 1.0, bins + 1)
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
    for axis, (name, values, threshold, noun) in zip(axes, panels):
        _coverage_panel(axis, np.asarray(values, dtype=np.float64), threshold, noun, edges, log_counts)
        axis.set_title(name, fontsize=10, color=INK)
    legend = [Patch(facecolor=KEPT_GREY, label="kept"), Patch(facecolor=SERIES[0], label="dropped by the rule")]
    figure.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False, fontsize=9, labelcolor=INK)
    figure.suptitle("Missing data per voxel and per experiment, with the cleaning thresholds", x=0.01, ha="left",
                    fontsize=11, color=INK)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    return figure


def _coverage_panel(axis, values: np.ndarray, threshold: float | None, noun: str, edges: np.ndarray,
                    log_counts: bool) -> None:
    """One histogram of missing shares: what the threshold drops in colour, the rest grey, the threshold noted.

    A value above the threshold is dropped, as in cleaning; one equal to it is kept.
    """
    dropped = values > threshold if threshold is not None else np.zeros(len(values), dtype=bool)
    data, colours = [values[~dropped]], [KEPT_GREY]
    if dropped.any():
        data.append(values[dropped])
        colours.append(SERIES[0])
    axis.hist(data, bins=edges, stacked=True, color=colours, edgecolor="white", linewidth=0.5, log=log_counts)
    if threshold is not None:
        count = int(dropped.sum())
        on_right = threshold > 0.6
        axis.axvline(threshold, color=INK_SECONDARY, linewidth=1.2, linestyle="--")
        axis.annotate(f"threshold {threshold:.0%}\n{count:,} {noun if count != 1 else noun[:-1]} dropped",
                      xy=(threshold, 1.0), xycoords=("data", "axes fraction"), xytext=(-6 if on_right else 6, -6),
                      textcoords="offset points", ha="right" if on_right else "left", va="top", fontsize=9,
                      color=INK)
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("share missing (0 to 1), linear, from 0", fontsize=8, color=INK_SECONDARY)
    axis.set_ylabel(noun + (", log scale" if log_counts else ""), color=INK_SECONDARY)
    _style_plain_axis(axis)


STRUCTURE_VIEWS = ("sagittal", "coronal")


def plot_structure_levels(atlas: Atlas, depths: Iterable[int] = (3, 5, 7), plane: int = 20, view: str = "sagittal"):
    """One plane of the brain, drawn once per tree depth, each voxel in the colour of its ancestor at that depth.

    Shows what a level of the structure tree means on the brain: a coarse
    level paints a few large regions, a fine level many small ones. A voxel
    whose own label is shallower than the depth has no label at that level
    and is drawn grey. The colours are Allen's own, from the structure tree.

    depths  tree depths to show, one panel each (the root is depth 0)
    plane   grid index of the plane: z for a sagittal view (on the full grid
            0 to 57, the midline between 28 and 29), x for a coronal view (0 to 66)
    view    "sagittal" (a side view, anterior on the left) or "coronal" (a front view)
    """
    check_choice("view", view, STRUCTURE_VIEWS)
    depths = list(depths)
    letter, size = ("z", atlas.grid.dims[2]) if view == "sagittal" else ("x", atlas.grid.dims[0])
    if not 0 <= plane < size:
        raise ValueError(f"a {view} plane must be between 0 and {size - 1}, got {plane}")

    ontology = atlas.ontology
    structure = atlas.annotation[atlas.brain_flat].astype(np.int64)
    figure, axes = plt.subplots(1, len(depths), figsize=(4.6 * len(depths), 3.9), squeeze=False)
    unlabelled = False
    for axis, depth in zip(axes[0], depths):
        ancestors = ontology.ancestors(structure, depth)   # 0 where the voxel's label is shallower
        unlabelled = unlabelled or bool((ancestors == 0).any())
        colours = ontology.map_structures(ancestors, lambda sid: to_rgb(ontology.colour(sid) if sid else KEPT_GREY))
        # One volume per colour channel, cut at the plane, stacked into an image; outside the brain is white.
        volumes = [atlas.volume(colours[:, channel]) for channel in range(3)]
        cuts = [volume[plane] if view == "sagittal" else volume[:, :, plane].T for volume in volumes]
        axis.imshow(np.nan_to_num(np.dstack(cuts), nan=1.0), interpolation="nearest")
        count = len(np.unique(ancestors[ancestors > 0]))
        axis.set_title(f"Depth {depth}: {count:,} structure{'' if count == 1 else 's'}", fontsize=10, color=INK)
        axis.axis("off")

    if unlabelled:
        figure.legend(handles=[Patch(facecolor=KEPT_GREY, label="no label at this depth")], loc="lower center",
                      frameon=False, fontsize=9, labelcolor=INK)
    figure.suptitle(f"Atlas labels by depth of the structure tree, {view} plane {letter} = {plane} "
                    f"({plane * atlas.grid.voxel_mm:.1f} mm)", fontsize=11, color=INK)
    figure.tight_layout(rect=(0, 0.07 if unlabelled else 0, 1, 0.93))
    return figure


# ----- similarity maps ----------------------------------------------------------

# The grid axes (x 0, y 1, z 2) that run across and down each view's image, as `_plane_image` cuts it.
VIEW_IMAGE_AXES = {"coronal": (2, 1), "sagittal": (0, 1), "horizontal": (0, 2)}
SEED_COLOUR = SERIES[2]   # the seed's cross: palette slot 3, which stands out on every colour of magma


def plot_similarity_maps(atlas: Atlas, clean: CleanIndex, seed_row: int, maps: dict,
                         views: Iterable[str] = ("coronal", "horizontal", "sagittal"),
                         vmin: float | None = None, vmax: float | None = None, cmap: str = "magma",
                         title: str | None = None):
    """AGEA-style maps: each voxel coloured by its similarity to one seed, on planes through the seed.

    Drawing only: nothing is built, trained or searched here.

    seed_row    the seed's clean row; every view is cut through its grid point, marked with a cross
    maps        {row title: values}, drawn top to bottom. Values are either one
                similarity per clean voxel (a full map, as exact search gives), or
                a tuple (ids, scores): a result list, ids being clean rows (FAISS's
                -1 for an empty slot is skipped). Note the order: FAISS's search
                returns (distances, ids). Cleaned voxels a list did not return are
                grey; voxels outside the cleaned data are blank.
    views       planes through the seed, left to right, oriented as in `plot_dropped_voxels`
    vmin, vmax  one colour scale for every row; by default the range of the first map
    title       the figure title; None names the seed's structure and grid point
    """
    views = list(views)
    for view in views:
        check_choice("view", view, DROPPED_VIEWS)
    n_clean = len(clean.voxel_rows)
    if not 0 <= int(seed_row) < n_clean:
        raise ValueError(f"seed_row must be a clean row from 0 to {n_clean - 1}, got {seed_row}")
    if not maps:
        raise ValueError("maps is empty: give at least one {row title: values}")
    flat = atlas.brain_flat[clean.voxel_rows[int(seed_row)]]
    seed = [int(value) for value in atlas.grid.flat_to_xyz(flat)]
    rows = {name: _similarity_values(values, n_clean) for name, values in maps.items()}
    first = next(iter(rows.values()))[0]
    low, high = (np.nanmin(first) if vmin is None else vmin), (np.nanmax(first) if vmax is None else vmax)

    in_clean = atlas.volume(np.ones(n_clean, dtype=np.float32), clean.voxel_rows)
    shapes = [_plane_image(in_clean, view, seed[DROPPED_VIEWS[view][1]]).shape for view in views]
    inches = 9.0 / sum(columns for _, columns in shapes)          # per voxel, so the views fill 9 inches
    height = len(rows) * (inches * max(image_rows for image_rows, _ in shapes) + 0.35) + 0.9
    figure, axes = plt.subplots(len(rows), len(views), figsize=(10.5, height), squeeze=False, layout="constrained",
                                gridspec_kw={"width_ratios": [columns for _, columns in shapes]})
    for row, (name, (values, listed)) in enumerate(rows.items()):
        volume = atlas.volume(values, clean.voxel_rows)
        missed = np.where(np.isnan(volume) & np.isfinite(in_clean), 0.0, np.nan)   # cleaned, not returned
        for axis, view in zip(axes[row], views):
            letter, dim, _ = DROPPED_VIEWS[view]
            if listed:
                axis.imshow(_plane_image(missed, view, seed[dim]), cmap=ListedColormap([KEPT_GREY]),
                            interpolation="nearest")
            image = axis.imshow(_plane_image(volume, view, seed[dim]), cmap=cmap, vmin=low, vmax=high,
                                interpolation="nearest")
            across, down = VIEW_IMAGE_AXES[view]
            axis.plot(seed[across], seed[down], marker="+", markersize=12, markeredgewidth=1.5, color=SEED_COLOUR)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.spines[:].set_visible(False)
            if row == 0:
                axis.set_title(f"{view}, {letter} = {seed[dim]} ({seed[dim] * atlas.grid.voxel_mm:.1f} mm)",
                               fontsize=9, color=INK_SECONDARY)
        axes[row, 0].set_ylabel(name, fontsize=10, color=INK)

    figure.colorbar(image, ax=axes, shrink=0.6, label="similarity to the seed (correlation)")
    legend = [Line2D([], [], linestyle="none", marker="+", markersize=10, markeredgewidth=1.5, color=SEED_COLOUR,
                     label="seed voxel")]
    if any(listed for _, listed in rows.values()):
        legend.append(Patch(facecolor=KEPT_GREY, label="in the cleaned data, not returned by the search"))
    figure.legend(handles=legend, loc="outside lower center", ncol=len(legend), frameon=False, fontsize=9,
                  labelcolor=INK)
    acronym = atlas.ontology.acronym(int(atlas.annotation[flat]))
    figure.suptitle(title or f"Similarity to a seed voxel in {acronym}, grid point ({seed[0]}, {seed[1]}, {seed[2]})",
                    fontsize=11, color=INK)
    return figure


def _similarity_values(values, n_clean: int) -> tuple[np.ndarray, bool]:
    """One value per clean voxel (NaN where a result list returned nothing), and whether `values` was a list."""
    if isinstance(values, tuple) and len(values) == 2:
        ids, scores = (np.asarray(part).ravel() for part in values)
        if len(ids) != len(scores):
            raise ValueError(f"a result list needs one score per id, got {len(ids)} ids and {len(scores)} scores")
        kept = ids >= 0                                    # FAISS fills an empty slot with -1
        if (ids[kept] >= n_clean).any():
            raise ValueError(f"result ids must be clean rows below {n_clean:,}")
        full = np.full(n_clean, np.nan, dtype=np.float32)
        full[ids[kept]] = scores[kept]
        return full, True
    full = np.asarray(values, dtype=np.float32).ravel()
    if len(full) != n_clean:
        raise ValueError(f"a full map needs one value per clean voxel ({n_clean:,}), got {len(full):,}")
    return full, False


def plot_similarity_by_rank(sets: dict, marked: Iterable[int] = (1, 10, 100),
                            band: tuple[float, float] | None = (0.25, 0.75),
                            title: str = "Similarity of each query's exact neighbours, by rank"):
    """The median similarity of a query's k-th exact neighbour against k, one line per dataset.

    sets    {name: scores}: one row per query and one column per rank, best first, as similarities
            (inner products of unit rows). A `NeighborLists`, such as an exact truth, is read through
            its `.scores`.
    marked  ranks whose medians are marked and written on each line; ranks beyond a set's depth are skipped
    band    the quantiles of the queries shaded around each line; None draws no band

    Drawing only: nothing is searched here. At most three sets, in the module's palette order.
    """
    if not sets:
        raise ValueError("sets is empty: give at least one {name: scores}")
    if len(sets) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} sets fit the palette, got {len(sets)}")
    arrays = {name: np.asarray(getattr(values, "scores", values), dtype=float) for name, values in sets.items()}
    for name, scores in arrays.items():
        if scores.ndim != 2 or 0 in scores.shape:
            raise ValueError(f"{name!r} needs one row per query and one column per rank, got shape {scores.shape}")
    marked = sorted(int(rank) for rank in marked)

    figure, axis = plt.subplots(figsize=(8, 4))
    handles = []
    for (name, scores), colour in zip(arrays.items(), SERIES):
        ranks = np.arange(1, scores.shape[1] + 1)
        median = np.nanmedian(scores, axis=0)
        if band is not None:
            low, high = np.nanquantile(scores, band, axis=0)
            axis.fill_between(ranks, low, high, color=colour, alpha=0.15, linewidth=0)
        axis.plot(ranks, median, color=colour, linewidth=1.8)
        shown = [rank for rank in marked if rank <= len(ranks)]
        for rank in shown:
            axis.plot(rank, median[rank - 1], marker="o", markersize=6, color=colour, markeredgecolor="white",
                      markeredgewidth=0.8)
            axis.annotate(f"{median[rank - 1]:.3f}", (rank, median[rank - 1]), xytext=(4, 5),
                          textcoords="offset points", fontsize=8, color=INK_SECONDARY)
        handles.append(Line2D([], [], color=colour, linewidth=1.8, marker="o", markersize=6, markeredgecolor="white",
                              label=f"{name} ({len(scores):,} queries)"))
    if band is not None:
        handles.append(Patch(facecolor=INK_SECONDARY, alpha=0.15,
                             label=f"shaded: queries between the {band[0]:.0%} and {band[1]:.0%} quantiles"))

    axis.set_xscale("log")
    ticks = [rank for rank in marked if rank <= max(scores.shape[1] for scores in arrays.values())]
    if ticks:
        axis.set_xticks(ticks, labels=[f"{rank:,}" for rank in ticks])
        axis.set_xticks([], minor=True)
    axis.set_xlabel("rank of the neighbour in the exact list (log scale)", color=INK_SECONDARY)
    axis.set_ylabel("similarity to the query (correlation),\nmedian over queries", color=INK_SECONDARY)
    axis.set_title(title, fontsize=11, color=INK, loc="left")
    _style_plain_axis(axis)
    axis.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9,
                labelcolor=INK)
    figure.tight_layout()
    return figure


# ----- clustering figures -------------------------------------------------------

# Cluster maps show the shapes of clusters, not which is which, so their colours repeat: matplotlib's tab20
# without its greys (grey is for unassigned voxels) and its pinks (magenta is the seed's cluster), strong
# colours first. They are drawn faded toward white, so that the seed's cluster, in full magenta, stands out.
CLUSTER_COLOURS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#bcbd22", "#17becf",
                   "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#dbdb8d", "#9edae5")
CLUSTER_FADE = 0.35                     # the share of white mixed into every cluster's colour but the seed's
FADED_CLUSTER_COLOURS = tuple(tuple(channel + (1 - channel) * CLUSTER_FADE for channel in to_rgb(colour))
                              for colour in CLUSTER_COLOURS)
SEED_CLUSTER_COLOUR = "#ff00aa"
# Drawn values: -1 unassigned (grey), 0 to 15 another cluster (its label mod 16), 16 the seed's cluster.
CLUSTER_PALETTE = ListedColormap([KEPT_GREY, *FADED_CLUSTER_COLOURS, SEED_CLUSTER_COLOUR])
SEED_EDGE = [patheffects.withStroke(linewidth=4.0, foreground=INK)]   # the black edge of the white seed marks


def plot_cluster_maps(atlas: Atlas, clean: CleanIndex, seed_row: int, clusterings: dict,
                      views: Iterable[str] = ("coronal", "horizontal", "sagittal"), title: str | None = None):
    """Cluster maps: each voxel coloured by its cluster, on planes through one seed, one row per clustering.

    Drawing only: nothing is clustered or scored here. Layout and views as in `plot_similarity_maps`.

    seed_row     the seed's clean row; every view is cut through its grid point, marked with a cross.
                 The seed's own cluster is drawn in magenta and outlined; the other clusters are faded.
    clusterings  {row title: one integer cluster label per clean voxel}, drawn top to bottom. A label
                 of -1 (unassigned, as HDBSCAN gives) is grey; voxels outside the cleaned data are blank.
    title        the figure title; None names the seed's structure and grid point

    The other clusters' colours repeat every len(CLUSTER_COLOURS) clusters, and the legend says so.
    """
    views = _checked_views(views)
    flat, seed = _seed_point(atlas, clean, seed_row)
    if not clusterings:
        raise ValueError("clusterings is empty: give at least one {row title: labels}")
    rows = {name: _cluster_labels(name, labels, len(clean.voxel_rows)) for name, labels in clusterings.items()}

    in_clean = atlas.volume(np.ones(len(clean.voxel_rows), dtype=np.float32), clean.voxel_rows)
    shapes = [_plane_image(in_clean, view, seed[DROPPED_VIEWS[view][1]]).shape for view in views]
    inches = 9.0 / sum(columns for _, columns in shapes)          # per voxel, so the views fill 9 inches
    height = len(rows) * (inches * max(image_rows for image_rows, _ in shapes) + 0.35) + 0.9
    figure, axes = plt.subplots(len(rows), len(views), figsize=(10.5, height), squeeze=False, layout="constrained",
                                gridspec_kw={"width_ratios": [columns for _, columns in shapes]})
    for row, (name, labels) in enumerate(rows.items()):
        colours, own = _cluster_volumes(atlas, clean, labels, seed_row)
        for axis, view in zip(axes[row], views):
            letter, dim, _ = DROPPED_VIEWS[view]
            across, down = VIEW_IMAGE_AXES[view]
            _cluster_panel(axis, colours, own, view, seed[dim], cross=(seed[across], seed[down]))
            if row == 0:
                axis.set_title(f"{view}, {letter} = {seed[dim]} ({seed[dim] * atlas.grid.voxel_mm:.1f} mm)",
                               fontsize=9, color=INK_SECONDARY)
        axes[row, 0].set_ylabel(f"{name}\n{_cluster_count(labels):,} clusters", fontsize=10, color=INK)

    _cluster_legend(figure, cross=True, seed_cluster=any(labels[int(seed_row)] >= 0 for labels in rows.values()),
                    unassigned=any((labels < 0).any() for labels in rows.values()))
    acronym = atlas.ontology.acronym(int(atlas.annotation[flat]))
    figure.suptitle(title or f"Clusters around a seed voxel in {acronym}, grid point ({seed[0]}, {seed[1]}, {seed[2]})",
                    fontsize=11, color=INK)
    return figure


def plot_cluster_planes(atlas: Atlas, clean: CleanIndex, labels,
                        views: Iterable[str] = ("coronal", "horizontal", "sagittal"), n_planes: int = 5,
                        planes: dict | None = None, seed_row: int | None = None, title: str | None = None):
    """One clustering on several planes of each view: one strip of planes per view, each voxel coloured by its cluster.

    Drawing only: nothing is clustered or scored here. Colours as in `plot_cluster_maps`.

    labels    one integer cluster label per clean voxel; -1 (unassigned) is grey; voxels outside the
              cleaned data are blank
    views     one strip each, top to bottom, oriented as in `plot_dropped_voxels`
    n_planes  planes per view, evenly spaced through the cleaned voxels leaving out the two end planes,
              as `plot_dropped_voxels` spaces them
    planes    {view: grid indices} to choose a view's planes instead (x for coronal, y for horizontal,
              z for sagittal); views left out get `n_planes`
    seed_row  a clean row to single out: its cluster is drawn in magenta and outlined on every plane
              (the other clusters faded), and its cross is drawn on the plane through it. Of a view's
              evenly spaced planes, the one nearest the seed is moved onto the seed's plane.
              None, the default, singles out nothing.
    title     the figure title; None gives the number of clusters, and the seed's structure if there is one
    """
    views = _checked_views(views)
    planes = dict(planes or {})
    for view in planes:
        check_choice("view", view, DROPPED_VIEWS)
    if int(n_planes) < 1:
        raise ValueError(f"n_planes must be at least 1, got {n_planes}")
    labels = _cluster_labels("labels", labels, len(clean.voxel_rows))
    flat, seed = _seed_point(atlas, clean, seed_row) if seed_row is not None else (None, None)

    in_clean = atlas.volume(np.ones(len(clean.voxel_rows), dtype=np.float32), clean.voxel_rows)
    chosen = {}
    for view in views:
        letter, dim, _ = DROPPED_VIEWS[view]
        if view in planes:
            picked = sorted({int(plane) for plane in planes[view]})
            outside = [plane for plane in picked if not 0 <= plane < atlas.grid.dims[dim]]
            if outside or not picked:
                raise ValueError(f"a {view} plane must be between 0 and {atlas.grid.dims[dim] - 1}, "
                                 f"got {outside or 'none'}")
        else:
            along = 2 - dim                                    # the volume's axes are (z, y, x)
            occupied = np.flatnonzero(np.isfinite(in_clean).any(axis=tuple(a for a in range(3) if a != along)))
            spaced = np.linspace(occupied[0], occupied[-1], int(n_planes) + 2)[1:-1].round().astype(int)
            if seed is not None:
                spaced[np.abs(spaced - seed[dim]).argmin()] = seed[dim]
            picked = sorted(set(spaced.tolist()))
        chosen[view] = picked

    # One strip per view, as tall as its images need at the width of one panel.
    columns = max(len(picked) for picked in chosen.values())
    panel = 10.0 / columns
    heights = [panel * rows / width + 0.55 for rows, width in (_plane_image(in_clean, view, 0).shape for view in views)]
    figure = plt.figure(figsize=(10.5, sum(heights) + 1.0), layout="constrained")
    strips = figure.subfigures(len(views), 1, squeeze=False, height_ratios=heights).ravel()
    colours, own = _cluster_volumes(atlas, clean, labels, seed_row)
    for strip, view in zip(strips, views):
        letter, dim, direction = DROPPED_VIEWS[view]
        across, down = VIEW_IMAGE_AXES[view]
        axes = strip.subplots(1, columns, squeeze=False)[0]
        for axis, plane in zip(axes, chosen[view]):
            through_seed = seed is not None and plane == seed[dim]
            _cluster_panel(axis, colours, own, view, plane, cross=(seed[across], seed[down]) if through_seed else None)
            axis.set_title(f"{letter} = {plane} ({plane * atlas.grid.voxel_mm:.1f} mm)", fontsize=9,
                           color=INK if through_seed else INK_SECONDARY)
        for axis in axes[len(chosen[view]):]:
            axis.axis("off")
        strip.suptitle(f"{view} planes ({direction})", fontsize=10, color=INK)

    _cluster_legend(figure, cross=seed is not None, seed_cluster=own is not None, unassigned=bool((labels < 0).any()))
    where = ""
    if seed is not None:
        acronym = atlas.ontology.acronym(int(atlas.annotation[flat]))
        where = f", seed voxel in {acronym} at grid point ({seed[0]}, {seed[1]}, {seed[2]})"
    figure.suptitle(title or f"{_cluster_count(labels):,} clusters{where}", fontsize=11, color=INK)
    return figure


def _checked_views(views: Iterable[str]) -> list[str]:
    views = list(views)
    for view in views:
        check_choice("view", view, DROPPED_VIEWS)
    return views


def _seed_point(atlas: Atlas, clean: CleanIndex, seed_row: int) -> tuple[int, list[int]]:
    """The seed's flat grid index and its grid point (x, y, z), after checking it is a clean row."""
    n_clean = len(clean.voxel_rows)
    if not 0 <= int(seed_row) < n_clean:
        raise ValueError(f"seed_row must be a clean row from 0 to {n_clean - 1}, got {seed_row}")
    flat = int(atlas.brain_flat[clean.voxel_rows[int(seed_row)]])
    return flat, [int(value) for value in atlas.grid.flat_to_xyz(flat)]


def _cluster_labels(name, labels, n_clean: int) -> np.ndarray:
    labels = np.asarray(labels).ravel()
    if len(labels) != n_clean or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name!r} needs one integer label per clean voxel ({n_clean:,}), "
                         f"got {len(labels):,} of type {labels.dtype}")
    return labels


def _cluster_count(labels: np.ndarray) -> int:
    return len(np.unique(labels[labels >= 0]))


def _cluster_volumes(atlas: Atlas, clean: CleanIndex, labels: np.ndarray, seed_row: int | None):
    """The volume to draw (values as `CLUSTER_PALETTE` reads them) and the seed's cluster as 1s (None if no seed)."""
    n = len(CLUSTER_COLOURS)
    values = np.where(labels >= 0, labels % n, -1)
    own = None
    if seed_row is not None and labels[int(seed_row)] >= 0:      # an unassigned seed has no cluster to single out
        mine = labels == labels[int(seed_row)]
        values = np.where(mine, n, values)
        own = np.nan_to_num(atlas.volume(mine.astype(np.float32), clean.voxel_rows))
    return atlas.volume(values.astype(np.float32), clean.voxel_rows), own


def _cluster_panel(axis, colours: np.ndarray, own: np.ndarray | None, view: str, plane: int,
                   cross: tuple[int, int] | None = None) -> None:
    """One plane of clusters, the seed's cluster outlined white on black, and the seed's cross when given."""
    axis.imshow(_plane_image(colours, view, plane), cmap=CLUSTER_PALETTE, vmin=-1.5,
                vmax=len(CLUSTER_COLOURS) + 0.5, interpolation="nearest")
    if own is not None and _plane_image(own, view, plane).any():
        outline = axis.contour(_plane_image(own, view, plane), levels=[0.5], colors="white", linewidths=1.3)
        outline.set_path_effects(SEED_EDGE)
    if cross is not None:
        axis.plot(*cross, marker="+", markersize=13, markeredgewidth=2.0, color="white", path_effects=SEED_EDGE)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.spines[:].set_visible(False)


def _cluster_legend(figure, cross: bool, seed_cluster: bool, unassigned: bool) -> None:
    """The seed's marks when drawn, a strip of the other clusters' colours, and grey when there is a -1."""
    entries = []
    if cross:
        entries.append((Line2D([], [], linestyle="none", marker="+", markersize=11, markeredgewidth=2.0,
                               color="white", path_effects=SEED_EDGE), "seed voxel"))
    if seed_cluster:
        entries.append((Patch(facecolor=SEED_CLUSTER_COLOUR, edgecolor="white", linewidth=1.3,
                              path_effects=SEED_EDGE), "the seed's cluster"))
    entries.append((tuple(Patch(facecolor=colour) for colour in FADED_CLUSTER_COLOURS[:4]),
                    f"other clusters (colours repeat every {len(CLUSTER_COLOURS)})"))
    if unassigned:
        entries.append((Patch(facecolor=KEPT_GREY), "unassigned (-1)"))
    handles, texts = zip(*entries)
    figure.legend(handles, texts, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="outside lower center",
                  ncol=len(entries), frameon=False, fontsize=9, labelcolor=INK)


def plot_louvain_sweep(runs, reference: pd.DataFrame | None = None, reference_label: str = "Ward",
                       title: str = "Louvain clustering: label score by number of clusters"):
    """A Louvain resolution sweep: label score against number of clusters, one line per graph.

    runs       the sweep's rows (a list of dicts or a DataFrame), each with
               `resolution` and the `clusters` and `label_score` of
               `ClusterScorer.describe`, and a `graph` name, a `neighbors`
               count or both to say which graph it ran on. A `shuffled` column,
               when present, is drawn as a dotted chance line at its mean.
    reference  another method's rows with `clusters` and `label_score` (Ward's
               cuts, say), drawn as one dashed ink line named `reference_label`

    One line per graph name, then per neighbour count within it, in the order
    the runs list them. Drawing only: nothing is clustered or scored here.
    Each line gets the colour and marker of `INDEX_STYLES`, so at most five fit.
    """
    table = pd.DataFrame(runs)
    keys = [key for key in ("graph", "neighbors") if key in table.columns]
    if not keys:
        raise ValueError("each run needs a `graph` name or a `neighbors` count to say which line it is on")
    graphs = list(table.groupby(keys, sort=False, dropna=False))
    if len(graphs) > len(INDEX_STYLES):
        raise ValueError(f"at most {len(INDEX_STYLES)} graphs fit the palette, got {len(graphs)}")
    figure, axis = plt.subplots(figsize=(8, 4))
    for (values, line), (colour, marker) in zip(graphs, INDEX_STYLES):
        line = line.sort_values("resolution")
        axis.plot(line["clusters"], line["label_score"], color=colour, marker=marker, linewidth=1.5,
                  markersize=7, markeredgecolor="white", markeredgewidth=0.8,
                  label=_graph_label(dict(zip(keys, values))))
    if reference is not None:
        axis.plot(reference["clusters"], reference["label_score"], color=INK, marker="s", linewidth=1.2,
                  linestyle="--", markersize=6, markeredgecolor="white", label=reference_label)
    if "shuffled" in table.columns:
        axis.axhline(table["shuffled"].mean(), color=INK_SECONDARY, linewidth=0.9, linestyle=":",
                     label="shuffled clusters (chance)")

    axis.set_xscale("log")
    low, high = axis.get_xlim()
    powers = range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)
    ticks = [step * 10 ** power for power in powers for step in (1, 2, 5) if low <= step * 10 ** power <= high]
    if len(ticks) >= 2:                                  # plain numbers rather than 2 x 10^1
        axis.set_xticks(ticks, labels=[f"{tick:,g}" for tick in ticks])
        axis.set_xticks([], minor=True)
    resolutions = table["resolution"]
    axis.set_xlabel(f"clusters (resolution {resolutions.min():g} to {resolutions.max():g}, left to right; "
                    "log scale)", color=INK_SECONDARY)
    axis.set_ylabel("label score (mean Wu-Palmer\nsimilarity to cluster-mates)", color=INK_SECONDARY)
    axis.set_title(title, fontsize=11, color=INK, loc="left")
    _style_plain_axis(axis)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), title="graph", frameon=False, fontsize=9,
                title_fontsize=9, labelcolor=INK)
    figure.tight_layout()
    return figure


def _graph_label(keys: dict) -> str:
    """A line's name: its graph's name, its neighbour count, or both, as in "expression, 30 neighbors"."""
    parts = []
    if not pd.isna(keys.get("graph", math.nan)):
        parts.append(str(keys["graph"]))
    if not pd.isna(keys.get("neighbors", math.nan)):
        parts.append(f"{keys['neighbors']:g} neighbors")
    return ", ".join(parts)


# ----- trade-off figures ------------------------------------------------------

# Colour by family: families share the three palette colours, and the marker
# shape tells apart the families that share one.
FAMILY_STYLES = {
    "graph": (SERIES[0], "o"),
    "quantization": (SERIES[1], "o"),
    "composite": (SERIES[1], "^"),
    "compression": (SERIES[2], "D"),
    "tree": (INK_SECONDARY, "v"),
    "hash": (INK_SECONDARY, "X"),
}
OTHER_FAMILY_STYLE = (INK_SECONDARY, "o")
FLAT_STYLE = (INK, "s")

# Colour by index: five hues of the course palette that stay apart for
# colour-blind readers whichever two sit side by side on a white page. Checked
# with the dataviz skill's method (OKLab distance x100, Machado simulation):
# every pair is at least 8.3 apart under protan and deutan simulation (target 8)
# and 17.2 apart in normal vision (floor 15). Orange is left out: in normal
# vision it is too close to red and yellow, and under red-green simulation to
# green. Each index also has its own marker, so colour is never the only cue.
# Yellow and aqua are below 3:1 contrast on white, so these figures always
# carry a legend.
INDEX_STYLES = (
    ("#257de0", "o"),   # blue
    ("#008a17", "^"),   # green
    ("#f2a600", "D"),   # yellow
    ("#00b894", "v"),   # aqua
    ("#ec4647", "P"),   # red
)
BEATEN_GREY = AXIS

# Plain names for the result columns the trade-off figures can be asked to use.
COLUMN_NAMES = {
    "latency_ms_median": "single-query latency, median (ms)",
    "latency_ms_mean": "single-query latency, mean (ms)",
    "latency_ms_p95": "single-query latency, 95th percentile (ms)",
    "seconds_per_1000_queries": "batch time per 1,000 queries (s)",
    "batch_seconds": "batch time for the query set (s)",
    "memory_mb": "index size (MB)",
    "bytes_per_vector": "index size per vector (bytes)",
    "wu_palmer@10": "label similarity (Wu-Palmer), top 10",
    "wu_palmer@100": "label similarity (Wu-Palmer), top 100",
}

# The corner names used on the course slide. The accuracy corner is named after
# the measure behind it, by the start of its column name.
CORNER_TITLES = {"accuracy": "High accuracy", "speed": "Low computation", "memory": "Low memory"}
ACCURACY_TITLES = {"recall@": "High recall", "wu_palmer@": "High label similarity"}

# Marker areas in points squared: on the triangle, the smallest and largest
# (see MarkerScale); on the scatter, fixed; and for points drawn as beaten.
SMALLEST_MARKER = 30.0
LARGEST_MARKER = 400.0
SCATTER_MARKER = 40.0
BEATEN_MARKER = 14.0

# Opacity of faint (beaten) points, and of the lines joining each index's settings.
FADED = 0.25
SWEEP_LINE = 0.4

NAME_MODES = ("direct", "numbered", "legend", "none")

# Forward and inverse of each axis scale, for fitting limits with a margin.
SCALES = {
    "linear": (lambda value: value, lambda value: value),
    "log": (np.log10, lambda value: 10.0 ** value),
    "logit": (lambda value: np.log10(value / (1.0 - value)), lambda value: 1.0 / (1.0 + 10.0 ** -value)),
}


@dataclass
class TradeoffOptions:
    """How a trade-off figure is drawn. Every option has a default; pass only those you change.

    Every figure (scatter, triangle, bars, ranks):
      display_names, shorten, colour_by, legend, figsize, return_table and
      flat_time, below. The bar and rank charts take their other options as
      their own arguments.
      flat_time      Flat's single-query time (ms) for speed-up over Flat, when
                     the rows passed hold no Flat row; it wins over the Flat row's

    The scatter and the triangle:
      names          "direct" (the default): each index named beside its point.
                     "numbered": a number beside each index, and a key in the legend.
                     "legend": no text on the points; the legend names the indexes.
                     "none": no names.
      display_names  {label: name} to show instead of an index's label; wins over `shorten`
      shorten        True (the default) shortens FAISS names, as `short_name` describes
      highlight      labels of the indexes to name; the others are drawn but not named
      colour_by      "family", "index", or None (the default): by index when the
                     figure shows at most five indexes, by family otherwise
      fade_beaten    draw faintly the points another index beats on all three
                     scores; None (the default): only when no index shows a sweep
      frontier       draw beaten points small and grey; on the scatter also join,
                     in each panel, the points no other point beats there
      legend         "below", "right" or "none". None (the default): below the
                     scatter, right of the triangle. The triangle takes "right" or "none".
      figsize        figure size in inches. None (the default) picks one and
                     enlarges it to make room for the legend.
      return_table   return (figure, table) instead of the figure: the triangle's
                     table with each index's display name and key number

    The triangle only:
      marker_sizes   "range" (the default): the lowest average score shown gets the
                     smallest marker and the highest the largest, and the legend
                     gives those averages. "absolute": sizes for averages from 0
                     to 1, the same in every triangle.
      note           True (the default) prints the reading guide under the
                     triangle; False leaves it off.

    The scatter only:
      panels         the goals on the x axes, in order: ("speed", "memory") (the
                     default), ("speed",) or ("memory",). In the memory panel an
                     index shown at several settings is one point, its most
                     accurate setting, since settings do not change an index's size.
      setting_values write each setting's value beside its point, for indexes
                     shown at several settings (the default)
      xlim, ylim     axis limits; xlim may be {"speed": (low, high), "memory": (low, high)}.
                     None (the default) fits every point that is not hollow.
                     Points beyond a limit are drawn at the edge as arrows.
      accuracy_scale "linear" (the default) or "logit", which spaces 0.9, 0.99 and
                     0.999 evenly; values of exactly 1 sit beyond a logit axis
      x_scale        "auto" (the default): log, or linear when the values span
                     less than ten times; or "log", or "linear"
      speed_axis     "time" (the default): single-query time in the speed panel.
                     "speed-up": times faster than Flat (Flat's time divided by
                     the index's), on a log axis, with Flat as the line at 1 and
                     never a point. Needs Flat's time (see `flat_time`).
    """

    names: str = "direct"
    display_names: dict[str, str] | None = None
    shorten: bool = True
    highlight: Iterable[str] | None = None
    colour_by: str | None = None
    fade_beaten: bool | None = None
    frontier: bool = False
    legend: str | None = None
    figsize: tuple[float, float] | None = None
    return_table: bool = False
    marker_sizes: str = "range"
    note: bool = True
    panels: tuple[str, ...] = ("speed", "memory")
    setting_values: bool = True
    xlim: tuple[float, float] | dict[str, tuple[float, float]] | None = None
    ylim: tuple[float, float] | None = None
    accuracy_scale: str = "linear"
    x_scale: str = "auto"
    speed_axis: str = "time"
    flat_time: float | None = None

    def __post_init__(self):
        check_choice("names", self.names, NAME_MODES)
        check_choice("speed_axis", self.speed_axis, ("time", "speed-up"))
        check_choice("colour_by", self.colour_by, ("family", "index", None))
        check_choice("legend", self.legend, ("below", "right", "none", None))
        check_choice("accuracy_scale", self.accuracy_scale, ("linear", "logit"))
        check_choice("x_scale", self.x_scale, ("auto", "log", "linear"))
        check_choice("marker_sizes", self.marker_sizes, ("range", "absolute"))
        self.panels = (self.panels,) if isinstance(self.panels, str) else tuple(self.panels)
        for goal in self.panels:
            check_choice("panels", goal, ("speed", "memory"))
        if self.highlight is not None:
            self.highlight = {self.highlight} if isinstance(self.highlight, str) else set(self.highlight)

    def x_limits(self, goal: str) -> tuple[float, float] | None:
        """The x limits asked for in the panel of `goal`, or None."""
        return self.xlim.get(goal) if isinstance(self.xlim, dict) else self.xlim


@dataclass(frozen=True)
class MarkerScale:
    """Marker areas for average scores on the triangle: the smallest marker at `low`, the largest at `high`.

    `relative` marks a scale fitted to the averages shown, which the legend says.
    When `low` equals `high` (every average the same) every marker is the middle size.
    """

    low: float = 0.0
    high: float = 1.0
    relative: bool = False

    @classmethod
    def for_scores(cls, averages: pd.Series, mode: str) -> MarkerScale:
        """The scale for `mode`: "range" runs from the lowest of `averages` to the highest, "absolute" from 0 to 1."""
        if mode == "absolute" or averages.empty:
            return cls()
        return cls(float(averages.min()), float(averages.max()), relative=True)

    def area(self, average):
        """Marker area in points squared for an average score, or for a Series of them."""
        if self.high > self.low:
            share = (average - self.low) / (self.high - self.low)
        else:
            share = average * 0 + 0.5   # every average the same: the middle size, as a number or a Series
        return SMALLEST_MARKER + (LARGEST_MARKER - SMALLEST_MARKER) * share

    def legend_entries(self) -> list[tuple[float, str]]:
        """(average, label) for each size the legend shows."""
        if not self.relative:
            return [(average, f"average score {average:g}") for average in (0.25, 0.5, 1.0)]
        if self.high <= self.low:
            return [(self.low, f"average score {self.low:.2f} (every point shown)")]
        middle = (self.low + self.high) / 2
        return [(self.low, f"average score {self.low:.2f} (lowest shown)"),
                (middle, f"average score {middle:.2f}"),
                (self.high, f"average score {self.high:.2f} (highest shown)")]


def plot_tradeoff_triangle(triangle: TradeoffTriangle, ax=None, title: str | None = None, **options):
    """Each index on the course's recall / speed / memory triangle (lesson 9, slide 26).

    A point's position shows the mix of its three scores, so it leans toward
    the goal the index does best at, relative to the other indexes shown.
    Marker size shows the average of the three scores, by default from the
    lowest average shown to the highest (`marker_sizes`). The triangle reads best
    with one point per index (`points` or `settings` of `TradeoffTriangle`);
    the scatter shows whole sweeps. Pass `ax` to place the triangle in a larger
    figure. `options` are those of `TradeoffOptions`; the scatter-only ones
    are ignored. Returns the figure, or (figure, table) with `return_table=True`.
    """
    options = TradeoffOptions(**options)
    where = options.legend or "right"
    check_choice("legend, on the triangle,", where, ("right", "none"))
    view = IndexView(triangle, options)
    own_figure = ax is None
    if own_figure:
        figure, ax = plt.subplots(figsize=options.figsize or (9.5, 7.0))
    else:
        figure = ax.figure
    table = triangle.table

    outline = [CORNERS["speed"], CORNERS["accuracy"], CORNERS["memory"], CORNERS["speed"]]
    ax.plot(*zip(*outline), color=AXIS, linewidth=1.0, zorder=0)
    ax.plot(0.5, math.sqrt(3) / 6, marker="+", markersize=9, color=AXIS, zorder=0)   # the centre: an even mix
    _label_corners(ax, triangle)
    placer = NamePlacer(ax)
    grey = table["beaten"] & options.frontier
    # Small grey points have a fixed size, so only the others set the range.
    sizes = MarkerScale.for_scores(table.loc[~grey, "average_score"], options.marker_sizes)
    areas = sizes.area(table["average_score"])
    drawn: set[str] = set()
    for rows in view.sweeps:
        _draw_index(ax, placer, view, rows, table["x"], table["y"], areas, grey, drawn)

    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.3, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    if where == "right":
        handles = _legend_handles(view, drawn, sizes=sizes)
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), ncol=1 if len(handles) <= 16 else 2,
                  frameon=False, fontsize=8, labelcolor=INK, labelspacing=1.0, handletextpad=1.0)
    if options.note:
        ax.text(0.0, 0.0, _triangle_note(view, drawn), transform=ax.transAxes, va="top", fontsize=8,
                color=INK_SECONDARY)
    ax.set_title(title or "Each index on the recall, speed and memory triangle", loc="left", fontsize=11,
                 color=INK)
    if own_figure:
        figure.tight_layout()
    return _result(figure, view)


def plot_tradeoff_scatter(triangle: TradeoffTriangle, title: str | None = None, **options):
    """The same indexes on plain axes: accuracy against speed, and against memory.

    A companion to the triangle. Nothing is rescaled, so values can be read
    off directly. An index shown at several settings has its points joined in
    order, and each point carries the value of the setting that varies (named
    at the first point). With `speed_axis="speed-up"` the speed panel shows
    times faster than Flat instead of time. `options` are those of
    `TradeoffOptions`. Returns the figure, or (figure, table) with `return_table=True`.
    """
    options = TradeoffOptions(**options)
    view = IndexView(triangle, options)
    accuracy = triangle.columns["accuracy"]
    speed_up = options.speed_axis == "speed-up" and "speed" in options.panels
    reference = triangle.flat_time(options.flat_time) if speed_up else None     # fails clearly without Flat's time
    panels = {goal: view.panel_rows(goal) for goal in options.panels}
    figure, axes = plt.subplots(1, len(panels), figsize=options.figsize or (0.8 + 5.4 * len(panels), 4.8),
                                sharey=True, squeeze=False)
    ylim = options.ylim or _accuracy_limits(view, panels.values())
    drawn: set[str] = set()
    for ax, (goal, rows) in zip(axes[0], panels.items()):
        _scatter_panel(ax, view, goal, rows, ylim, drawn, reference if goal == "speed" else None)
    axes[0][0].set_ylabel(_column_name(accuracy), color=INK_SECONDARY)
    against = " and ".join("speed-up over Flat" if speed_up and goal == "speed" else goal for goal in options.panels)
    figure.suptitle(title or f"{_column_name(accuracy)} against {against}, raw values", x=0.01, ha="left",
                    fontsize=11, color=INK)
    _figure_legend(figure, _legend_handles(view, drawn), options.legend or "below", grow=options.figsize is None)
    return _result(figure, view)


# The bar chart's named sets of measures (V18). A set says which numbers to
# show, which rows by default, and which measure sorts them by default.
@dataclass(frozen=True)
class MeasureSet:
    """A named set of bar-chart measures, with the rows it shows and the measure that sorts them, by default."""

    measures: tuple[str, ...]
    rows: str
    sort_by: str


MEASURE_SETS = {
    "overview": MeasureSet(("recall@100", "latency_ms_median", "memory_mb", "build_seconds", "wu_palmer@100"),
                           rows="chosen", sort_by="memory_mb"),
    "near_exact": MeasureSet(("misses_per_1000", "latency_ms_median", "speed_up"), rows="settings",
                             sort_by="misses_per_1000"),
    "lists": MeasureSet(("share_scanned", "recall@100", "latency_ms_median"), rows="settings",
                        sort_by="share_scanned"),
    "rerank": MeasureSet(("candidates_rescored", "recall@100", "latency_ms_median", "memory_mb"), rows="settings",
                         sort_by="candidates_rescored"),
    "code_size": MeasureSet(("stored_bytes", "recall@100", "build_seconds", "latency_ms_median"), rows="chosen",
                            sort_by="stored_bytes"),
    "tree": MeasureSet(("latency_ms_median", "recall@100"), rows="chosen", sort_by="latency_ms_median"),
}
# The rank chart's measures unless others are asked for: the overview set.
DEFAULT_MEASURES = MEASURE_SETS["overview"].measures
# Measures bounded by 1, on a linear axis from 0 by default; every other measure defaults to a log axis.
BOUNDED = ("recall", "reference_recall", "ndcg", "mrr", "wu_palmer", "share_scanned")
BAR_SCALES = ("log", "linear", "fitted")
GUIDE = "#e7e7e7"   # the hairline a dot sits on
# Values within these of each other share a rank, unless the caller says otherwise.
DEFAULT_RANK_TOLERANCES = {"recall@100": 0.005, "wu_palmer@100": 0.005}


def plot_tradeoff_bars(source, indexes: Iterable[str] | None = None, measures="overview", rows: str | None = None,
                       settings: dict[str, dict] | None = None, flat: str = "off", accuracy: str = "recall@100",
                       sort_by: str | None = None, by_family: bool = False, values: bool = True,
                       scales: dict[str, str] | None = None, chance=None, better: dict[str, bool] | None = None,
                       title: str | None = None, **options):
    """Several numbers per index side by side, one panel per measure, all panels in one row order.

    A bar where the panel's axis is linear and starts at 0, so its length is
    honest; a dot on a thin guide line where the axis is log or does not
    start at 0. Each mark carries its value, panel titles carry the units,
    and index names sit once, on the y axis.

    source     result rows (`ResultsTable.frame`), or a TradeoffTriangle, used as it is
    indexes    labels to show (default: every index but Flat). Labels with no
               rows yet, such as KD-trees not yet run, are skipped quietly.
    measures   a set name from `MEASURE_SETS` (default "overview"), or a list of columns
    rows       "chosen": one row per index at its chosen setting (D54).
               "settings": one row per setting that can fill the list (D53),
               grouped by index, the setting in the row label.
               Default: the set's (chosen for overview, code_size and tree;
               settings for near_exact, lists and rerank), else "chosen".
    settings   {label: settings} that override the chosen setting, as in the other figures
    flat       "off" (default), "point" (Flat as a row) or "line" (Flat's value
               as a dashed line in each panel)
    accuracy   the accuracy column in use; misses per 1,000 derive from it
    sort_by    any shown measure, best first. Default: the set's (index size,
               smallest first, for overview), else the first measure. An
               index's settings stay together, sorted by its best value.
    by_family  group by family, families in order of their best index (default False)
    values     write each value beside its mark (default True)
    scales     {measure: "log", "linear" (from 0, bars) or "fitted" (linear,
               fitted to the values, dots)}. Default: linear for recall, label
               score and share scanned; log for every other measure.
    chance     {measure: value} for a dotted chance line, or one number for
               every label-score panel (0.271 for random lists at k = 100)
    better     {measure: True when higher is better}, for columns the figures do not know
    `options`: display_names, shorten, colour_by, legend, figsize,
    return_table and flat_time, as in `TradeoffOptions`.

    Returns the figure, or (figure, table) with `return_table=True`. Returns
    None, drawing nothing, when none of the indexes has rows.
    """
    named = MEASURE_SETS.get(measures) if isinstance(measures, str) else None
    columns = list(named.measures) if named else ([measures] if isinstance(measures, str) else list(measures))
    mode = rows or (named.rows if named else "chosen")
    check_choice("rows", mode, ROW_MODES)
    triangle = triangle_for(source, indexes, rows=mode, settings=settings, flat=flat, accuracy=accuracy)
    if triangle is None:
        return None
    options = TradeoffOptions(**options)
    view = IndexView(triangle, options)
    data = triangle.per_index(options.flat_time) if mode == "chosen" else triangle.with_derived(options.flat_time)
    columns = _measures(columns, data)
    accuracy = triangle.columns["accuracy"]
    sort_by = sort_by or (named.sort_by if named else columns[0])
    order = _bar_order(data, sort_by, higher_is_better(sort_by, better), by_family)
    if isinstance(chance, (int, float)):
        chance = {column: float(chance) for column in columns if column.startswith("wu_palmer")}
    references = _references(triangle, columns, options.flat_time, chance)
    labels = _bar_labels(view, order, mode)
    row_height = 0.42 if any("\n" in label for label in labels) else 0.3
    figure, axes = plt.subplots(1, len(columns), sharey=True, squeeze=False,
                                figsize=options.figsize or (2.2 + 2.4 * len(columns), 1.6 + row_height * len(order)))
    breaks = _group_breaks(data, order, mode, by_family)
    drawn: set[str] = set()
    for ax, column in zip(axes[0], columns):
        scale = (scales or {}).get(column) or _bar_scale(column)
        check_choice(f"scales[{column!r}]", scale, BAR_SCALES)
        _bar_panel(ax, view, data.loc[order, column].astype(float), scale, values, references[column], drawn)
        ax.set_title(textwrap.fill(_panel_title(column, accuracy), 26), fontsize=9, color=INK, pad=14)
        for position in breaks:
            ax.axhline(position - 0.5, color=AXIS, linewidth=0.8)
    first = axes[0][0]
    first.set_yticks(range(len(order)), labels)
    first.tick_params(axis="y", labelsize=8, length=0)
    first.set_ylim(len(order) - 0.5, -0.5)
    shown = "Each setting that can fill the list" if mode == "settings" else "Each index at its chosen setting"
    figure.suptitle(title or f"{shown}, sorted by {_panel_title(sort_by, accuracy)}", x=0.01, ha="left",
                    fontsize=11, color=INK)
    _figure_legend(figure, _bar_legend(view, drawn), options.legend or "below", grow=options.figsize is None)
    return _result(figure, view, data[columns])


def plot_tradeoff_ranks(source, indexes: Iterable[str] | None = None, measures: Iterable[str] = DEFAULT_MEASURES,
                        tolerances: dict[str, float] | None = None, highlight: Iterable[str] | None = None,
                        better: dict[str, bool] | None = None, settings: dict[str, dict] | None = None,
                        title: str | None = None, **options):
    """Each index's rank on several measures, joined by a line: rank 1, the best, at the top.

    A compact answer to which index is best at what. Each index is named at
    both ends of its line, with its rank there ("=3" marks a shared rank),
    never along it. A note on the figure says that ranks hide the size of the
    gaps. Each index is at its chosen setting.

    source      result rows (`ResultsTable.frame`), or a TradeoffTriangle with
                one setting per index, used as it is
    indexes     labels to rank (default: every index but Flat); labels with no
                rows are skipped quietly
    settings    {label: settings} that override the chosen setting
    measures    result columns, in order along the chart. The default is
                recall@100, single-query time, index size, build time and the
                label score; derived columns (`DERIVED_COLUMNS`) may be named.
    tolerances  {measure: tolerance}: values within it, in the measure's own
                units, share a rank. The default ties recall@100 and the label
                score within 0.005; other measures rank exactly.
    highlight   labels to draw in colour, the others in grey; None (the
                default) colours every index (by index for five or fewer)
    better      {measure: True when higher is better}, for columns the figures do not know
    `options`: display_names, shorten, colour_by, figsize, return_table and
    flat_time, as in `TradeoffOptions`.
    Returns the figure, or (figure, table) with `return_table=True`; the table
    then holds each index's ranks. Returns None when none of the indexes has rows.
    """
    triangle = triangle_for(source, indexes, rows="chosen", settings=settings)
    if triangle is None:
        return None
    options = TradeoffOptions(**options)
    view = IndexView(triangle, options)
    rows = triangle.per_index(options.flat_time)
    measures = _measures([measures] if isinstance(measures, str) else list(measures), rows)
    tolerances = {**DEFAULT_RANK_TOLERANCES, **(tolerances or {})}
    directions = {measure: higher_is_better(measure, better) for measure in measures}
    ranks = pd.DataFrame({measure: tied_ranks(rows[measure], directions[measure], tolerances.get(measure, 0.0))
                          for measure in measures})
    styles = _rank_styles(view, highlight)

    figure, ax = plt.subplots(figsize=options.figsize or (3.8 + 1.3 * len(measures), 1.8 + 0.28 * len(rows)))
    xs = np.arange(len(measures))
    for x in xs:
        ax.axvline(x, color=AXIS, linewidth=0.8, zorder=0)
    for index in sorted(rows.index, key=lambda index: styles[index][2]):     # grey lines first, coloured on top
        colour, marker, strong = styles[index]
        ax.plot(xs, ranks.loc[index].to_numpy(dtype=float), color=colour, marker=marker,
                markersize=5 if strong else 3, markeredgecolor="white", linewidth=1.6 if strong else 1.0,
                zorder=3 if strong else 2)
    _rank_names(ax, view, ranks[measures[0]], styles, x=0.0, side=-1)
    _rank_names(ax, view, ranks[measures[-1]], styles, x=float(xs[-1]), side=1)

    headers = [f"{textwrap.fill(_column_name(measure), 18)}\n{'highest' if directions[measure] else 'lowest'} = 1"
               for measure in measures]
    ax.set_xticks(xs, headers)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labelsize=8, colors=INK_SECONDARY, length=0)
    ax.set_yticks([])
    ax.set_xlim(-0.05, xs[-1] + 0.05)
    ax.set_ylim(len(rows) + 0.5, 0.5)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.text(0.0, -0.02, _rank_note(measures, tolerances), transform=ax.transAxes, va="top", fontsize=8,
            color=INK_SECONDARY)
    figure.suptitle(title or "Each index's rank on each measure (1 is the best)", x=0.01, ha="left", fontsize=11,
                    color=INK)
    figure.tight_layout()
    return _result(figure, view, ranks.add_prefix("rank "))


class IndexView:
    """The indexes of one figure: their rows, display names, key numbers and styles.

    Indexes are numbered, and coloured when coloured by index, in order of
    family and then name, so the key reads in groups. Flat has no number.
    """

    def __init__(self, triangle: TradeoffTriangle, options: TradeoffOptions):
        self.triangle = triangle
        self.options = options
        self.sweeps = [rows for _, rows in triangle.table.groupby(SWEEP_KEY, sort=False, dropna=False)]
        self.flat = [rows for rows in self.sweeps if _is_flat(rows)]
        self.indexes = sorted((rows for rows in self.sweeps if not _is_flat(rows)),
                              key=lambda rows: (str(rows["family"].iloc[0]), self.name(rows)))
        self._numbers = {_key(rows): number for number, rows in enumerate(self.indexes, start=1)}
        self.colour_by = options.colour_by or ("index" if len(self.indexes) <= len(INDEX_STYLES) else "family")
        if self.colour_by == "index" and len(self.indexes) > len(INDEX_STYLES):
            raise ValueError(f"colour_by='index' has {len(INDEX_STYLES)} colours and the figure shows "
                             f"{len(self.indexes)} indexes: colour by family, or show fewer indexes")
        self.has_sweeps = any(len(rows) > 1 for rows in self.sweeps)

    @property
    def fades(self) -> bool:
        """Whether beaten points are drawn faintly: as asked, or by default only when no index shows a sweep."""
        if self.options.frontier:
            return False
        if self.options.fade_beaten is None:
            return not self.has_sweeps
        return self.options.fade_beaten

    def name(self, rows: pd.DataFrame) -> str:
        """An index's display name: a name given in `display_names`, or its label, shortened."""
        if _is_flat(rows):
            return "Flat (exact)"
        label = rows["label"].iloc[0]
        given = self.options.display_names or {}
        if label in given:
            return given[label]
        return short_name(label) if self.options.shorten else label

    def number(self, rows: pd.DataFrame) -> int | None:
        return self._numbers.get(_key(rows))

    def style(self, rows: pd.DataFrame) -> tuple[str, str]:
        """An index's colour and marker."""
        if _is_flat(rows):
            return FLAT_STYLE
        if self.colour_by == "index":
            return INDEX_STYLES[self.number(rows) - 1]
        return FAMILY_STYLES.get(rows["family"].iloc[0], OTHER_FAMILY_STYLE)

    def is_named(self, rows: pd.DataFrame) -> bool:
        highlight = self.options.highlight
        return highlight is None or rows["label"].iloc[0] in highlight

    def tag(self, rows: pd.DataFrame) -> str | None:
        """The text written beside an index on the plot: its name or its number, or None."""
        if not self.is_named(rows):
            return None
        if self.options.names == "direct":
            return self.name(rows)
        if self.options.names == "numbered" and not _is_flat(rows):
            return str(self.number(rows))
        return None

    def hollow(self, rows: pd.DataFrame) -> pd.Series:
        """Rows drawn hollow: settings that cannot fill the result list, unless kept as they are."""
        return rows["unfair"] & (self.triangle.unfair != "keep")

    def counted(self, rows: pd.DataFrame) -> pd.Series:
        """Rows that set the axis limits: all but hollow ones, unless named in `settings`."""
        return ~self.hollow(rows) | (rows["choice"] == "named")

    def settings_text(self, rows: pd.DataFrame) -> str:
        """An index's settings, for the legend: 'efSearch 128', or 'efSearch 128 to 512' when they vary."""
        settings = [search_settings(text) for text in rows["search_params"]]
        parts = []
        for name in dict.fromkeys(name for values in settings for name in values):
            first, last = settings[0].get(name), settings[-1].get(name)
            varies = len({str(values.get(name)) for values in settings}) > 1
            parts.append(f"{name} {first} to {last}" if varies else f"{name} {first}")
        return ", ".join(parts)

    def value_texts(self, rows: pd.DataFrame) -> list[str]:
        """Each row's text in a sweep: the values of the settings that vary, named at the first row."""
        settings = [search_settings(text) for text in rows["search_params"]]
        varying = [name for name in dict.fromkeys(name for values in settings for name in values)
                   if len({str(values.get(name)) for values in settings}) > 1]
        return [", ".join(f"{name} {values.get(name)}" if position == 0 else str(values.get(name))
                          for name in varying)
                for position, values in enumerate(settings)]

    def entry(self, rows: pd.DataFrame) -> str:
        """An index's line in the legend: its key number when numbered, its name and its settings."""
        text = self.name(rows)
        settings = self.settings_text(rows)
        if settings:
            text = f"{text}, {settings}"
        if self.options.names == "numbered" and self.is_named(rows) and not _is_flat(rows):
            text = f"{self.number(rows)}  {text}"
        return text

    def lists_indexes(self) -> bool:
        """Whether the legend names each index, rather than only the families."""
        return self.colour_by == "index" or self.options.names in ("numbered", "legend")

    def panel_rows(self, goal: str) -> pd.DataFrame:
        """The rows a scatter panel draws: all of them, except in the memory panel.

        There an index shown at several settings is one point, its most
        accurate setting that is not hollow, since settings do not change an
        index's size and its sweep would be a vertical line.
        """
        table = self.triangle.table
        if goal != "memory" or not self.has_sweeps:
            return table
        accuracy = self.triangle.columns["accuracy"]
        best = []
        for rows in self.sweeps:
            counted = rows[self.counted(rows)]
            best.append((counted if len(counted) else rows)[accuracy].idxmax())
        return table.loc[best]

    def table(self) -> pd.DataFrame:
        """The triangle's table, with each index's display name and key number (empty for Flat)."""
        table = self.triangle.table.copy()
        table["name"] = ""
        table["number"] = pd.Series(pd.NA, index=table.index, dtype="Int64")
        for rows in self.sweeps:
            table.loc[rows.index, "name"] = self.name(rows)
            table.loc[rows.index, "number"] = self.number(rows)
        return table


class NamePlacer(Artist):
    """Texts beside points, placed each time the figure is drawn so that none overlap.

    Each text tries spots around its point, nearest first: right, upper right,
    lower right, left, upper left, lower left, above, below; then the same
    spots further out, joined to the point by a thin leader line. A spot is
    taken only if the text stays inside the axes and clear of the texts
    already placed, every marker, the axes' other text and any legend. When
    no spot is clear, the text goes where it overlaps least. Lower `priority`
    places first, so index names get the nearest spots and setting values the
    rest.

    Placing at draw time keeps the texts clear however the figure is laid out
    afterwards, for example by `tight_layout` or when saved at another size.
    """

    DIRECTIONS = ((1, 0), (1, 1), (1, -1), (-1, 0), (-1, 1), (-1, -1), (0, 1), (0, -1))
    GAPS = (3.0, 12.0, 24.0, 40.0)   # points between a marker's edge and its text; past the first, a leader line
    HORIZONTAL = {1: "left", 0: "center", -1: "right"}
    VERTICAL = {1: "bottom", 0: "center", -1: "top"}

    def __init__(self, ax):
        super().__init__()
        self._markers: list[tuple[float, float, float]] = []   # x, y, radius in points
        self._texts: list[tuple] = []
        self.placed: list[Annotation] = []                      # the texts as last drawn
        self.set_zorder(6)
        self.set_in_layout(False)
        ax.add_artist(self)

    def add_marker(self, x: float, y: float, area: float) -> None:
        """A marker of `area` square points at data (x, y), which no text may cover."""
        self._markers.append((float(x), float(y), math.sqrt(area) / 2))

    def add_text(self, text: str, x: float, y: float, area: float, colour: str = INK, size: float = 8.0,
                 priority: int = 0) -> None:
        """A text to place beside the marker of `area` square points at data (x, y)."""
        self._texts.append((priority, len(self._texts), text, float(x), float(y), math.sqrt(area) / 2, colour, size))

    def draw(self, renderer) -> None:
        if not self.get_visible():
            return
        ax = self.axes
        to_pixels = renderer.points_to_pixels(1.0)
        taken = [self._marker_box(x, y, radius * to_pixels) for x, y, radius in self._markers]
        taken += [text.get_window_extent(renderer) for text in ax.texts if text.get_visible() and text.get_text()]
        legends = [ax.get_legend(), *ax.figure.legends]
        taken += [legend.get_window_extent(renderer) for legend in legends if legend is not None]
        self.placed = []
        for _, _, text, x, y, radius, colour, size in sorted(self._texts):
            annotation = self._place(renderer, text, x, y, radius, colour, size, taken, to_pixels)
            annotation.draw(renderer)
            taken.append(Text.get_window_extent(annotation, renderer))
            self.placed.append(annotation)
        self.stale = False

    def _marker_box(self, x: float, y: float, radius: float) -> Bbox:
        px, py = self.axes.transData.transform((x, y))
        return Bbox.from_bounds(px - radius, py - radius, 2 * radius, 2 * radius)

    def _size(self, renderer, text: str, size: float) -> tuple[float, float]:
        """A text's width and height in pixels."""
        probe = Text(0, 0, text, fontsize=size)
        probe.set_figure(self.axes.figure)
        box = probe.get_window_extent(renderer)
        return box.width, box.height

    def _place(self, renderer, text, x, y, radius, colour, size, taken, to_pixels) -> Annotation:
        """The text at its spot: the first one clear, or else the one that overlaps least."""
        width, height = self._size(renderer, text, size)
        px, py = self.axes.transData.transform((x, y))
        best = None
        for ring, gap in enumerate(self.GAPS):
            distance = (radius + gap) * to_pixels
            for dx, dy in self.DIRECTIONS:
                step = distance / math.hypot(dx, dy)      # diagonal spots sit as far out as the others
                ox, oy = dx * step, dy * step
                box = Bbox.from_bounds(px + ox - width * (1 - dx) / 2, py + oy - height * (1 - dy) / 2,
                                       width, height)
                overlap = _overlap(box, taken, self.axes.bbox)
                if best is None or overlap < best[0]:
                    best = (overlap, ring, ox, oy, dx, dy)
                if overlap == 0:
                    break
            if best[0] == 0:
                break
        _, ring, ox, oy, dx, dy = best
        leader = (dict(arrowstyle="-", color=AXIS, linewidth=0.6, shrinkA=1.0, shrinkB=radius + 1.0)
                  if ring else None)
        annotation = Annotation(text, (x, y), xytext=(ox / to_pixels, oy / to_pixels), textcoords="offset points",
                                ha=self.HORIZONTAL[dx], va=self.VERTICAL[dy], fontsize=size, color=colour,
                                annotation_clip=False, arrowprops=leader)
        annotation.set_figure(self.axes.figure)
        annotation.axes = self.axes
        return annotation


def _overlap(box: Bbox, taken: list[Bbox], frame) -> float:
    """How much of `box` lies outside `frame` or on the boxes in `taken`, in square pixels.

    Leaving the frame counts ten times as much, so a text that cannot be clear
    still prefers to stay inside the axes.
    """
    box = box.padded(1.0)
    inside = Bbox.intersection(box, frame)
    outside = box.width * box.height - (inside.width * inside.height if inside is not None else 0.0)
    covered = 0.0
    for other in taken:
        common = Bbox.intersection(box, other)
        if common is not None:
            covered += common.width * common.height
    return 10.0 * outside + covered


def _draw_index(ax, placer: NamePlacer, view: IndexView, rows: pd.DataFrame, xs: pd.Series, ys: pd.Series,
                areas: pd.Series, grey: pd.Series, drawn: set[str], arrows: dict | None = None,
                values: bool = False) -> None:
    """One index: a faint line through its settings in order, its points, and its texts.

    xs, ys   where each row is drawn (the scatter moves points beyond its limits to the edge)
    areas    each row's marker area
    grey     rows to draw small and grey, as beaten (the frontier option)
    drawn    collects the conventions used, so the legend lists only those
    arrows   a marker for each row moved to the edge, pointing the way it went
    values   write each setting's value beside its point
    """
    colour, marker = view.style(rows)
    arrows = arrows or {}
    hollow = view.hollow(rows)
    faint = rows["beaten"] & view.fades & ~grey.loc[rows.index]
    if len(rows) > 1:
        ax.plot(xs.loc[rows.index], ys.loc[rows.index], color=colour, linewidth=1.5, alpha=SWEEP_LINE, zorder=1)

    sizes = {}
    for index in rows.index:
        is_grey, is_hollow, is_faint = bool(grey.loc[index]), bool(hollow.loc[index]), bool(faint.loc[index])
        point_colour = BEATEN_GREY if is_grey else colour
        sizes[index] = BEATEN_MARKER if is_grey else float(areas.loc[index])
        ax.scatter(xs.loc[index], ys.loc[index], s=sizes[index], marker=arrows.get(index, marker),
                   facecolors="white" if is_hollow else point_colour,
                   edgecolors=point_colour if is_hollow else "white", linewidths=1.5 if is_hollow else 0.8,
                   alpha=FADED if is_faint else 1.0, zorder=2 if is_grey or is_faint else 3, clip_on=False)
        placer.add_marker(xs.loc[index], ys.loc[index], sizes[index])
        drawn.update(flag for flag, used in (("hollow", is_hollow), ("faint", is_faint), ("grey", is_grey),
                                             ("off scale", index in arrows)) if used)

    clear = [index for index in rows.index if not (grey.loc[index] or faint.loc[index])]
    if values and len(rows) > 1 and view.options.setting_values and view.is_named(rows):
        for index, text in zip(rows.index, view.value_texts(rows)):
            if index in clear and text:
                placer.add_text(text, xs.loc[index], ys.loc[index], sizes[index], colour=INK_SECONDARY, size=7,
                                priority=1)
    tag = view.tag(rows)
    if tag:
        # Name the index at its last clear point; an index beaten everywhere is named in grey.
        anchor = clear[-1] if clear else rows.index[-1]
        placer.add_text(tag, xs.loc[anchor], ys.loc[anchor], sizes[anchor], colour=INK if clear else INK_SECONDARY)


def _scatter_panel(ax, view: IndexView, goal: str, rows: pd.DataFrame, ylim, drawn: set[str],
                   reference: float | None = None) -> None:
    """One panel of the scatter: accuracy against the column of `goal`.

    With `reference`, Flat's time, the speed panel shows times faster than
    Flat on a log axis instead: Flat is the dashed line at 1, never a point.
    """
    triangle, options = view.triangle, view.options
    column, accuracy = triangle.columns[goal], triangle.columns["accuracy"]
    if reference is not None:
        rows = rows[rows["family"] != FLAT_FAMILY]
        x_values = reference / rows[column].astype(float)
    else:
        x_values = rows[column].astype(float)
    counted = view.counted(rows)
    xlim, x_scale = options.x_limits(goal), options.x_scale
    if reference is not None:
        x_scale = "log"
        xlim = xlim or _limits(pd.concat([x_values[counted], pd.Series([1.0])]), "log")   # 1, Flat, stays in view
    elif x_scale == "auto":
        span = xlim or _limits(x_values[counted], "log", margin=0.0)
        x_scale = "log" if span and span[1] >= 10 * span[0] else "linear"
    xlim = xlim or _limits(x_values[counted], x_scale)
    _set_axis(ax, "x", x_scale, xlim)
    _set_axis(ax, "y", options.accuracy_scale, ylim)

    # Points beyond a limit are drawn on it, as an arrow pointing the way they went.
    arrows: dict = {}
    ys = _to_edge(rows[accuracy].astype(float), ylim, "v", "^", arrows)
    xs = _to_edge(x_values, xlim, "<", ">", arrows)

    grey = pd.Series(False, index=rows.index)
    if options.frontier:
        behind = beaten(rows.loc[counted, ["accuracy_score", f"{goal}_score"]])
        grey.loc[behind.index] = behind
        front = x_values.loc[behind[~behind].index].sort_values().index
        ax.plot(xs.loc[front], ys.loc[front], color=INK_SECONDARY, linewidth=1.0, zorder=1.5)
        drawn.add("frontier")
    if reference is not None:
        ax.axvline(1.0, color=INK_SECONDARY, linewidth=0.8, linestyle="--", zorder=0)
        ax.annotate(f"Flat (exact), {reference:.3g} {_unit(column)} per query", (1.0, 1.0),
                    xycoords=("data", "axes fraction"), xytext=(3, -3), textcoords="offset points",
                    ha="left", va="top", fontsize=7.5, color=INK_SECONDARY)

    placer = NamePlacer(ax)
    areas = pd.Series(SCATTER_MARKER, index=rows.index)
    for sweep in view.sweeps:
        part = rows.loc[rows.index.intersection(sweep.index)]
        if len(part):
            _draw_index(ax, placer, view, part, xs, ys, areas, grey, drawn, arrows, values=True)
    if triangle.flat == "line":
        _flat_line(ax, triangle, column, ylim, cost=reference is None)
        drawn.add("flat line")

    label = _column_name(column) + (", log scale" if x_scale == "log" else "")
    if reference is not None:
        label = "times faster than Flat, log scale\n(derived: Flat's median single-query time ÷ the index's)"
    if goal == "memory" and view.has_sweeps:
        label += "\nan index shown at several settings appears once, at its most accurate"
    ax.set_xlabel(label, color=INK_SECONDARY)
    _style_plain_axis(ax)


def _flat_line(ax, triangle: TradeoffTriangle, column: str, ylim, cost: bool = True) -> None:
    """Flat's accuracy as a dashed line, noted at the right edge with Flat's value on this panel's axis (`cost`)."""
    value = float(triangle.flat_row[triangle.columns["accuracy"]])
    at = f": {float(triangle.flat_row[column]):.3g} {_unit(column)}" if cost else ""
    if ylim is None or ylim[0] <= value <= ylim[1]:
        ax.axhline(value, color=INK_SECONDARY, linewidth=0.8, linestyle="--", zorder=0)
        text, where, coords = f"Flat (exact){at}", (1.0, value), ("axes fraction", "data")
    else:
        text, where, coords = f"Flat (exact){at}, off the scale at {value:.3g}", (1.0, 1.0), "axes fraction"
    ax.annotate(text, where, xycoords=coords, xytext=(-3, -3), textcoords="offset points", ha="right", va="top",
                fontsize=7.5, color=INK_SECONDARY)


def _accuracy_limits(view: IndexView, panels) -> tuple[float, float] | None:
    """Accuracy limits that fit every point not drawn hollow, and Flat's line when it is drawn."""
    accuracy = view.triangle.columns["accuracy"]
    values = [rows.loc[view.counted(rows), accuracy] for rows in panels]
    if view.triangle.flat == "line":
        values.append(pd.Series([view.triangle.flat_row[accuracy]]))
    return _limits(pd.concat(values), view.options.accuracy_scale)


def _limits(values, scale: str, margin: float = 0.06) -> tuple[float, float] | None:
    """Limits that fit `values` with a margin measured on the axis's own scale.

    Values the scale cannot show (0 or less on a log axis, 0 or 1 and beyond
    on a logit axis) are left out. None when no value is left.
    """
    values = np.asarray(values, dtype=float)
    if scale == "log":
        values = values[values > 0]
    elif scale == "logit":
        values = values[(values > 0) & (values < 1)]
    if not len(values):
        return None
    forward, inverse = SCALES[scale]
    low, high = forward(values.min()), forward(values.max())
    if high > low:
        pad = margin * (high - low)
    else:
        pad = max(abs(high) * 0.05, 0.01) if scale == "linear" else 0.1
    return float(inverse(low - pad)), float(inverse(high + pad))


def _to_edge(values: pd.Series, limits, below: str, above: str, arrows: dict) -> pd.Series:
    """Values beyond `limits` moved onto the nearer limit; `arrows` records the way each one went."""
    if limits is None:
        return values
    low, high = limits
    for index, value in values.items():
        if value < low or value > high:
            arrows.setdefault(index, below if value < low else above)
    return values.clip(low, high)


def _set_axis(ax, which: str, scale: str, limits) -> None:
    """An axis's scale, limits and plain tick labels: 0.1, 0.2, 0.5 rather than powers of ten, and no offset."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    (ax.set_xscale if which == "x" else ax.set_yscale)(scale)
    if limits is not None:
        (ax.set_xlim if which == "x" else ax.set_ylim)(limits)
    if scale == "log":
        decades = math.log10(limits[1] / limits[0]) if limits is not None else 99.0
        axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0) if decades <= 3 else (1.0,)))
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.set_minor_formatter(NullFormatter())
    elif scale == "linear":
        plain = ScalarFormatter(useOffset=False)
        plain.set_scientific(False)
        axis.set_major_formatter(plain)


def _figure_legend(figure, handles: list, where: str, grow: bool) -> None:
    """A legend outside the panels, with room made for it, so it covers no data and no name.

    Below the panels it takes as many columns as fit the figure's width. With
    `grow`, the figure is enlarged to hold it rather than the panels shrunk.
    """
    if where == "none" or not handles:
        figure.tight_layout()
        return
    renderer = figure.canvas.get_renderer()
    style = dict(handles=handles, frameon=False, fontsize=8, labelcolor=INK)
    if where == "right":
        legend = figure.legend(loc="center right", **style)
        width = legend.get_window_extent(renderer).width / figure.dpi      # inches
        if grow:
            figure.set_figwidth(figure.get_figwidth() + width)
        figure.tight_layout(rect=(0, 0, 1 - width / figure.get_figwidth() - 0.01, 1))
        return
    for columns in range(min(4, len(handles)), 0, -1):
        legend = figure.legend(loc="lower center", ncol=columns, **style)
        if columns == 1 or legend.get_window_extent(renderer).width <= figure.bbox.width:
            break
        legend.remove()
    height = legend.get_window_extent(renderer).height / figure.dpi        # inches
    if grow:
        figure.set_figheight(figure.get_figheight() + height)
    figure.tight_layout(rect=(0, height / figure.get_figheight() + 0.01, 1, 1))


def _legend_handles(view: IndexView, drawn: set[str], sizes: MarkerScale | None = None) -> list[Line2D]:
    """Legend entries for what the figure shows, and nothing else. `sizes` adds the triangle's size key."""
    triangle = view.triangle
    k = k_of(triangle.columns["accuracy"])
    handles = []
    if view.flat:
        handles.append(_marker_entry(*FLAT_STYLE, "Flat (exact)"))
    if "flat line" in drawn:
        handles.append(Line2D([], [], color=INK_SECONDARY, linewidth=0.8, linestyle="--", label="Flat (exact)"))
    if view.colour_by == "family":
        for family in dict.fromkeys(rows["family"].iloc[0] for rows in view.indexes):
            handles.append(_marker_entry(*FAMILY_STYLES.get(family, OTHER_FAMILY_STYLE), family))
    if view.lists_indexes():
        for rows in view.indexes:
            colour, marker = view.style(rows)
            handles.append(Line2D([], [], color=colour, marker=marker, markersize=7, markeredgecolor="white",
                                  linewidth=1.5, linestyle="-" if len(rows) > 1 else "none",
                                  label=view.entry(rows)))
    if "hollow" in drawn:
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=7, markerfacecolor="white",
                              markeredgecolor=INK_SECONDARY, label=f"hollow: the setting cannot fill the top {k}"))
    if "faint" in drawn:
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=7, color=INK_SECONDARY, alpha=FADED,
                              label="faint: beaten by another index on all three scores"))
    if "frontier" in drawn:
        handles.append(Line2D([], [], color=INK_SECONDARY, linewidth=1.0,
                              label="frontier: no other point is both more accurate and cheaper"))
    if "grey" in drawn:
        beaten_on = "on the panel's two values" if "frontier" in drawn else "on all three scores"
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=4, color=BEATEN_GREY,
                              label=f"small grey: beaten {beaten_on}"))
    if "off scale" in drawn:
        handles.append(Line2D([], [], linestyle="none", marker="v", markersize=6, color=INK_SECONDARY,
                              label="beyond the axis limit, drawn at the edge"))
    if len(triangle.dropped):
        handles.append(Line2D([], [], linestyle="none",
                              label=f"not drawn: {len(triangle.dropped)} settings that cannot fill the top {k}"))
    if sizes is not None:
        for average, label in sizes.legend_entries():
            # A legend marker's size is its width in points; a scatter's is its area.
            handles.append(Line2D([], [], linestyle="none", marker="o", markersize=math.sqrt(sizes.area(average)),
                                  color=AXIS, label=label))
    return handles


def _marker_entry(colour: str, marker: str, label: str) -> Line2D:
    return Line2D([], [], linestyle="none", marker=marker, markersize=7, color=colour, label=label)


def _triangle_note(view: IndexView, drawn: set[str]) -> str:
    """The reading guide printed under the triangle."""
    triangle = view.triangle
    accuracy = triangle.columns["accuracy"]
    k = k_of(accuracy)
    lines = [
        "Scores are relative to the indexes shown: on each axis 1 is the best of them and 0 the worst,",
        "so adding or removing an index moves the others. Speed and memory are scored on a log scale.",
        "Position shows the mix of an index's three scores; marker size shows their average.",
    ]
    if view.options.marker_sizes == "range":
        lines.append("Marker sizes run from the lowest average shown (smallest) to the highest (largest).")
    if triangle.accuracy_floor is not None:
        lines.append(f"Except {_column_name(accuracy)}: there 0 is chance ({triangle.accuracy_floor:.3g}), "
                     "not the worst index shown, so small differences stay small.")
    if "faint" in drawn or "grey" in drawn:
        look = "Faint" if "faint" in drawn else "Small and grey"
        lines.append(f"{look}: another index shown is at least as good on all three scores and better on one "
                     f"(differences under {triangle.tie:g} count as ties).")
    if "hollow" in drawn:
        lines += [f"Hollow: the setting cannot fill the top {k} (efSearch below {k}, or the IVF lists probed hold",
                  f"fewer than {k} items on average), so {_column_name(accuracy)} understates the index."]
    if len(triangle.dropped):
        lines.append(f"Not drawn: {len(triangle.dropped)} settings that cannot fill the top {k}.")
    if triangle.flat == "line":
        flat = triangle.flat_row
        values = "; ".join(f"{_column_name(triangle.columns[goal])} {float(flat[triangle.columns[goal]]):.3g}"
                           for goal in AXES)
        lines += ["Flat (exact) is not placed, so it moves no score:", f"{values}."]
    return "\n".join(lines)


def _label_corners(ax, triangle: TradeoffTriangle) -> None:
    """Each corner's goal, with the raw values that score 0 (the worst, or chance) and 1 (the best)."""
    ranges = triangle.ranges
    for goal, corner in CORNERS.items():
        column = triangle.columns[goal]
        zero, best = ranges[goal]
        floored = goal == "accuracy" and triangle.accuracy_floor is not None
        detail = f"{_column_name(column)}\n{'chance' if floored else 'worst'} {zero:.3g}, best {best:.3g}"
        on_top = corner[1] > 0
        title_offset, detail_offset = ((0, 32), (0, 7)) if on_top else ((0, -7), (0, -21))
        alignment = "bottom" if on_top else "top"
        ax.annotate(_corner_title(goal, column), corner, xytext=title_offset, textcoords="offset points",
                    ha="center", va=alignment, fontsize=10, color=INK)
        ax.annotate(detail, corner, xytext=detail_offset, textcoords="offset points",
                    ha="center", va=alignment, fontsize=8, color=INK_SECONDARY, linespacing=1.3)


def _measures(measures: list[str], rows: pd.DataFrame) -> list[str]:
    """The measures asked for; fails clearly on a column the rows do not hold."""
    missing = [measure for measure in measures if measure not in rows.columns]
    if missing:
        raise ValueError(f"no column {missing} in the results, nor among the derived columns {list(DERIVED_COLUMNS)}")
    return measures


def _bar_order(rows: pd.DataFrame, column: str, higher: bool, by_family: bool) -> list:
    """Row labels from the top: indexes in order of their best value on `column`, missing values last.

    Each index's rows stay together, in setting order. With `by_family`,
    families come first, in order of their best index.
    """
    keys = rows[SWEEP_KEY].astype(str).apply(" | ".join, axis=1)     # one key per built index
    values = rows[column].astype(float)
    best = values.groupby(keys).max() if higher else values.groupby(keys).min()
    groups = list(best.sort_values(ascending=not higher, na_position="last", kind="stable").index)
    if by_family:
        family = rows["family"].groupby(keys).first()
        groups = [group for name in dict.fromkeys(family[groups]) for group in groups if family[group] == name]
    return [index for group in groups for index in keys.index[(keys == group).to_numpy()]]


def _bar_labels(view: IndexView, order: list, mode: str) -> list[str]:
    """Row names for the y axis: the index's name, with its setting on a second line.

    With rows="settings" an index is named on its first row only; its other
    rows show just their setting.
    """
    labels, previous = [], None
    for index in order:
        rows = view.triangle.table.loc[[index]]
        setting = setting_text(search_settings(rows["search_params"].iloc[0]))
        if mode == "settings" and _key(rows) == previous:
            labels.append(setting)
        else:
            labels.append(f"{view.name(rows)}\n{setting}" if setting else view.name(rows))
        previous = _key(rows)
    return labels


def _group_breaks(rows: pd.DataFrame, order: list, mode: str, by_family: bool) -> list[int]:
    """Row positions where a thin line separates groups: each index's settings, or each family."""
    if mode == "settings":
        groups = [tuple(rows.loc[index, SWEEP_KEY]) for index in order]
    elif by_family:
        groups = [rows.loc[index, "family"] for index in order]
    else:
        return []
    return [position for position in range(1, len(groups)) if groups[position] != groups[position - 1]]


def _bar_scale(measure: str) -> str:
    """Linear from 0 for a measure bounded by 1 (recall, label score, share scanned); log for the rest."""
    return "linear" if measure.startswith(BOUNDED) else "log"


def _panel_title(measure: str, accuracy: str) -> str:
    """A panel's title with its unit; derived measures say so."""
    if measure == "misses_per_1000":
        return f"misses per 1,000 results, (1 − {accuracy}) × 1,000 (derived)"
    name = _column_name(measure)
    if measure.startswith(BOUNDED) and "(" not in name:
        name += " (0 to 1)"
    return name


def _references(triangle: TradeoffTriangle, measures: list[str], flat_time, chance) -> dict[str, list]:
    """Reference lines per measure, as (value, label, line style): Flat's value with flat="line", and chance."""
    references = {measure: [] for measure in measures}
    flat = triangle.flat_values(flat_time) if triangle.flat == "line" else None
    for measure in measures:
        try:
            value = float(flat[measure]) if flat is not None else math.nan
        except (KeyError, TypeError, ValueError):
            value = math.nan
        if not math.isnan(value):
            references[measure].append((value, "Flat", "--"))
    for measure, value in (chance or {}).items():
        if measure in references:
            references[measure].append((float(value), "chance", ":"))
    return references


def _panel_limits(values: list[float], scale: str) -> tuple[float, float]:
    """x limits: from 0 on a linear axis, fitted to the values otherwise, with room on the right for the text."""
    values = [value for value in values if not math.isnan(value)]
    if scale == "linear":
        return 0.0, 1.25 * max([*values, 0.0]) or 1.0
    if scale == "log":
        positive = [value for value in values if value > 0]
        if not positive:
            return 0.1, 10.0
        low, high = min(positive), max(positive)
        span = math.log10(high / low)
        return low / 10 ** max(0.15, 0.08 * span), high * 10 ** max(0.45, 0.2 * span)
    if not values:
        return 0.0, 1.0
    low, high = min(values), max(values)
    span = (high - low) or abs(high) * 0.1 or 1.0
    return low - 0.08 * span, high + 0.3 * span


def _bar_panel(ax, view: IndexView, data: pd.Series, scale: str, write_values: bool, references: list,
               drawn: set[str]) -> None:
    """One measure, top to bottom in the order of `data`, with its reference lines.

    "linear": a bar from 0, so its length is honest. "log" or "fitted": a dot
    on a thin guide line. A 0 cannot sit on a log axis, so it is an open dot
    at the left edge, always labelled.
    """
    low, high = _panel_limits([*data.dropna(), *(value for value, _, _ in references)], scale)
    _set_axis(ax, "x", "log" if scale == "log" else "linear", (low, high))
    for position, (index, value) in enumerate(data.items()):
        rows = view.triangle.table.loc[[index]]
        colour, marker = view.style(rows)
        if math.isnan(value):
            ax.annotate("no value", (low, position), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=7, color=INK_SECONDARY)
            continue
        hollow = bool(view.hollow(rows).iloc[0])
        at_edge = scale == "log" and value <= 0
        at = low if at_edge else value
        if scale == "linear":
            ax.barh(position, value, height=0.62, color="white" if hollow else colour, edgecolor=colour,
                    linewidth=0.9 if hollow else 0.0)
        else:
            ax.axhline(position, color=GUIDE, linewidth=0.6, zorder=0)
            ax.scatter(at, position, s=36, marker=marker, facecolors="white" if hollow or at_edge else colour,
                       edgecolors=colour, linewidths=1.2 if hollow or at_edge else 0.6, zorder=3, clip_on=False)
        drawn.update(flag for flag, used in (("hollow", hollow), ("edge", at_edge)) if used)
        if write_values or at_edge:
            ax.annotate(_short_number(value), (at, position), xytext=(5, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=7, color=INK_SECONDARY)

    for value, label, style in references:
        if scale == "log" and value <= 0:
            ax.annotate(f"{label} {_short_number(value)}, off the log scale", (0.0, 1.0), xycoords="axes fraction",
                        xytext=(0, 2), textcoords="offset points", ha="left", va="bottom", fontsize=7,
                        color=INK_SECONDARY)
        else:
            ax.axvline(value, color=INK_SECONDARY, linewidth=0.9, linestyle=style, zorder=4)
            ax.annotate(label, (value, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, color=INK_SECONDARY)
        drawn.add("flat line" if label == "Flat" else "chance")
    ax.set_xlabel({"log": "log scale", "linear": "linear, from 0", "fitted": "linear, not from 0"}[scale],
                  fontsize=8, color=INK_SECONDARY)
    _style_plain_axis(ax)


def _bar_legend(view: IndexView, drawn: set[str]) -> list:
    """Legend entries for the bar chart: the family colours when coloured by family, and the conventions drawn."""
    handles = []
    if view.colour_by == "family":
        # Bars carry no marker, so families that share a colour share an entry.
        by_colour: dict[str, list[str]] = {}
        for rows in [*view.flat, *view.indexes]:
            family = rows["family"].iloc[0]
            colour = view.style(rows)[0]
            name = "Flat (exact)" if family == FLAT_FAMILY else family
            if name not in by_colour.setdefault(colour, []):
                by_colour[colour].append(name)
        handles += [Patch(facecolor=colour, label=", ".join(names)) for colour, names in by_colour.items()]
    if "flat line" in drawn:
        handles.append(Line2D([], [], color=INK_SECONDARY, linewidth=0.9, linestyle="--", label="Flat (exact)"))
    if "chance" in drawn:
        handles.append(Line2D([], [], color=INK_SECONDARY, linewidth=0.9, linestyle=":", label="chance"))
    if "hollow" in drawn:
        k = k_of(view.triangle.columns["accuracy"])
        handles.append(Patch(facecolor="white", edgecolor=INK_SECONDARY,
                             label=f"hollow: the setting cannot fill the top {k}"))
    if "edge" in drawn:
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=6, markerfacecolor="white",
                              markeredgecolor=INK_SECONDARY, label="open dot at the left edge: 0, off a log axis"))
    return handles


def _rank_styles(view: IndexView, highlight) -> dict:
    """Each row's colour, marker and whether it stands out: every index coloured, or only those highlighted."""
    groups = [*view.flat, *view.indexes]
    if highlight is None:
        return {rows.index[0]: (*view.style(rows), True) for rows in groups}
    chosen = {highlight} if isinstance(highlight, str) else set(highlight)
    unknown = sorted(chosen - set(view.triangle.table["label"]))
    if unknown:
        raise ValueError(f"no index {unknown} in the chart to highlight")
    picked = [rows for rows in groups if rows["label"].iloc[0] in chosen]
    styles = {rows.index[0]: (BEATEN_GREY, "o", False) for rows in groups}
    for number, rows in enumerate(picked):
        style = INDEX_STYLES[number] if len(picked) <= len(INDEX_STYLES) else view.style(rows)
        styles[rows.index[0]] = (*style, True)
    return styles


def _rank_names(ax, view: IndexView, column: pd.Series, styles: dict, x: float, side: int) -> None:
    """Names at one end of the lines (`side` -1 for the left, 1 for the right), one row each, in rank order.

    Tied indexes share a rank, and the rows just below a tie are empty, so
    the tied names fill them, each joined to its point by a thin line.
    """
    table = view.triangle.table
    names = {index: view.name(table.loc[[index]]) for index in column.index}
    shared = column.value_counts()
    order = sorted(column.index, key=lambda index: (math.isnan(column[index]),
                                                    0.0 if math.isnan(column[index]) else column[index], names[index]))
    for slot, index in enumerate(order, start=1):
        rank = column[index]
        if math.isnan(rank):
            mark = "no value"
        else:
            mark = f"={rank:.0f}" if shared[rank] > 1 else f"{rank:.0f}"
            if slot != rank:
                ax.plot([x + side * 0.02, x + side * 0.1], [rank, slot], color=AXIS, linewidth=0.6, clip_on=False,
                        zorder=1)
        text = f"{names[index]}  {mark}" if side < 0 else f"{mark}  {names[index]}"
        ax.text(x + side * 0.12, slot, text, ha="right" if side < 0 else "left", va="center", fontsize=8,
                color=INK if styles[index][2] else INK_SECONDARY, clip_on=False)


def _rank_note(measures: list[str], tolerances: dict[str, float]) -> str:
    """The reading guide printed under the rank chart."""
    lines = ["Rank 1 is the best index on each measure. Ranks hide the size of the gaps:",
             "two neighbouring ranks can be almost equal or many times apart."]
    ties = [f"{_column_name(measure)} within {tolerances[measure]:g}" for measure in measures if tolerances.get(measure)]
    if ties:
        lines.append("Values within a tolerance share a rank, marked =: " + "; ".join(ties) + ".")
    return "\n".join(lines)


def _short_number(value: float) -> str:
    """A value as text with about three significant figures and no power of ten where avoidable: 0.998, 34.1, 1,003."""
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 0.001:
        return f"{value:.3g}"
    return f"{value:.1e}"


def _column_name(column: str) -> str:
    return COLUMN_NAMES.get(column) or DERIVED_COLUMNS.get(column, column)


def _unit(column: str) -> str:
    """The unit at the end of a column's plain name: 'ms' for 'single-query latency, median (ms)'."""
    unit = re.search(r"\(([^()]*)\)$", _column_name(column))
    return unit.group(1) if unit else ""


def _corner_title(goal: str, column: str) -> str:
    """A corner's name; the accuracy corner says which measure it shows."""
    if goal == "accuracy":
        for start, title in ACCURACY_TITLES.items():
            if column.startswith(start):
                return title
    return CORNER_TITLES[goal]


def _is_flat(rows: pd.DataFrame) -> bool:
    return rows["family"].iloc[0] == FLAT_FAMILY


def _key(rows: pd.DataFrame) -> tuple:
    """The identity of the index the rows belong to."""
    return tuple(rows[SWEEP_KEY].iloc[0])


def _result(figure, view: IndexView, extra: pd.DataFrame | None = None):
    """The figure, or (figure, table) when the table was asked for; `extra` adds its new columns to the table."""
    if not view.options.return_table:
        return figure
    table = view.table()
    if extra is not None:
        table = table.join(extra[[column for column in extra.columns if column not in table.columns]])
    return figure, table


def _style_plain_axis(ax) -> None:
    """Grey ticks and spines, with no top or right spine, as in the other figures."""
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
