"""Figures for the MERFISH side: the cell profile and cell-level seed maps.

Kept apart from `plots.py`, which holds the ISH figures.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .merfish import MerfishCleaning


def plot_cell_profile(profile: pd.DataFrame, genes: pd.DataFrame, cleaning: MerfishCleaning | None = None):
    """Three panels: transcripts per cell, genes detected per cell, and how often each gene is detected.

    Uses every loaded cell, before cleaning. Dashed lines mark the cleaning
    thresholds that are switched on, so the figure shows what a rule removes.
    """
    fig, (ax_counts, ax_genes, ax_detection) = plt.subplots(1, 3, figsize=(15, 4))

    transcripts = profile["transcripts"].to_numpy()
    bins = np.logspace(0, np.log10(max(float(transcripts.max()), 10.0)), 60)
    ax_counts.hist(np.clip(transcripts, 1, None), bins=bins, color="#4c72b0")
    ax_counts.set_xscale("log")
    ax_counts.set_xlabel("transcripts per cell (panel genes)")
    ax_counts.set_ylabel("cells")
    ax_counts.set_title("Transcripts per cell")

    ax_genes.hist(profile["genes_detected"].to_numpy(), bins=60, color="#4c72b0")
    ax_genes.set_xlabel(f"genes detected per cell (of {len(genes)})")
    ax_genes.set_ylabel("cells")
    ax_genes.set_title("Genes detected per cell")

    share = np.sort(genes["detection"].to_numpy())[::-1]
    ax_detection.plot(np.arange(1, len(share) + 1), share, color="#4c72b0")
    ax_detection.set_xlabel("gene, most to least often detected")
    ax_detection.set_ylabel("share of cells in which detected")
    ax_detection.set_title("Detection per gene")

    if cleaning is not None:
        for value, ax in ((cleaning.min_counts, ax_counts), (cleaning.max_counts, ax_counts),
                          (cleaning.min_genes, ax_genes)):
            if value is not None:
                ax.axvline(value, color="black", linestyle="--", linewidth=1)
        if cleaning.min_gene_detection is not None:
            ax_detection.axhline(cleaning.min_gene_detection, color="black", linestyle="--", linewidth=1)

    fig.tight_layout()
    return fig


def plot_seed_map(cells: pd.DataFrame, similarity: np.ndarray, seed_row: int, ax=None, title: str | None = None):
    """The cells of the seed's section, coloured by correlation with the seed: a cell-level AGEA map.

    Coronal view: left to right across (z_ccf), top to bottom down (y_ccf).
    `similarity` has one value per cell, as `MerfishWorkspace.seed_similarity` returns.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    sections = cells["brain_section_label"].to_numpy()
    section = sections[seed_row]
    in_section = sections == section

    x = cells["z_ccf"].to_numpy()[in_section]
    y = cells["y_ccf"].to_numpy()[in_section]
    points = ax.scatter(x, y, c=similarity[in_section], s=0.3, cmap="magma", linewidths=0, rasterized=True)
    ax.plot(cells["z_ccf"].iloc[seed_row], cells["y_ccf"].iloc[seed_row], marker="+", color="cyan",
            markersize=14, markeredgewidth=2)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("left to right (mm)")
    ax.set_ylabel("top to bottom (mm)")
    ax.set_title(title or f"Correlation with the seed cell, section {section}")
    plt.colorbar(points, ax=ax, label="Pearson correlation")
    return ax
