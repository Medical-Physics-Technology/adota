"""The difficulty score against several dose models, per score decile.

- :func:`score_decile_trend_figure`: the median of one metric per decile of the averaged
  difficulty score over all beamlets, one line per model.

Follows :func:`src.figures.difficulty_engine_grids.difficulty_trend_figure`, which cannot be
called here because it reads a ``field_decile`` column and labels the axis "within field".
The five fit models are solid lines in the house palette, ADoTA is the red dashed line of
:data:`src.figures.engine_drivers.ENGINE_STYLE`, and the pencil beam is a grey reference
underneath. Every model keeps its colour across figures. Saves through
:func:`save_figure_as_publication_formats`.
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.figures.al_curves import COLORS, LINESTYLES, style_axis
from src.figures.axes_utils import save_figure_as_publication_formats
from src.figures.difficulty_engine_grids import MARKERS

MODEL_ORDER: Tuple[str, ...] = ("C0", "C1", "X0", "U0", "T012", "adota", "pba")
FIT_MODELS: Tuple[str, ...] = MODEL_ORDER[:5]
# Palette index 1 is the red kept for ADoTA, so the fit models skip it.
FIT_COLOR_INDICES: Tuple[int, ...] = (0, 2, 3, 4, 5)

MODEL_LABELS: Mapping[str, str] = {
    "C0": "C0",
    "C1": "C1",
    "X0": "X0",
    "U0": "U0",
    "T012": "T012",
    "adota": "ADoTA (EXP-0019, evaluated)",
    "pba": "Pencil beam (reference)",
}


def _model_styles() -> Dict[str, dict]:
    styles: Dict[str, dict] = {
        model: {"color": COLORS[index], "linestyle": LINESTYLES[0], "linewidth": 1.8, "marker": marker,
                "markersize": 5, "zorder": 3}
        for model, index, marker in zip(FIT_MODELS, FIT_COLOR_INDICES, MARKERS)
    }
    # ADoTA: the red dashed convention of ENGINE_STYLE["ADoTA"], heavier and on top.
    styles["adota"] = {"color": "#d62728", "linestyle": LINESTYLES[1], "linewidth": 2.2, "zorder": 4}
    # The pencil beam is a reference: grey, underneath, no emphasis.
    styles["pba"] = {"color": "0.55", "linestyle": LINESTYLES[2], "linewidth": 1.8, "zorder": 2}
    return styles


MODEL_STYLES: Mapping[str, dict] = _model_styles()
DECILE_XLABEL = "Difficulty-score decile, all beamlets (1 = easiest, 10 = hardest)"


def score_decile_trend_figure(deciles: pd.DataFrame, value_column: str, *, figure_path: str, ylabel: str,
                              title: str, caption: str = "",
                              formats: Sequence[str] = ("png", "pdf")) -> List[Path]:
    """Median of one metric per difficulty-score decile, one line per model.

    Args:
        deciles: One row per model and decile, with columns ``model``, ``decile`` (1 = easiest,
            10 = hardest, deciles of the averaged score over all beamlets) and ``value_column``.
        value_column: The column of ``deciles`` to draw, ``median_gpr_2_2`` or ``median_mape``.
        figure_path: Output stem; each of ``formats`` is written beside it.
        ylabel: The y axis label, naming the metric and its unit.
        title: The axis title.
        caption: Optional text under the axis.
        formats: File extensions to write.

    Raises:
        ValueError: ``value_column`` (or ``model`` / ``decile``) is not a column of ``deciles``,
            or ``deciles`` holds a model outside :data:`MODEL_ORDER`.
    """
    missing = [column for column in ("model", "decile", value_column) if column not in deciles.columns]
    if missing:
        raise ValueError(f"deciles has no column(s) {missing}; its columns are {list(deciles.columns)}")
    present = [str(model) for model in deciles["model"].unique()]
    unknown = sorted(set(present) - set(MODEL_ORDER))
    if unknown:
        raise ValueError(f"unknown model(s) {unknown} in deciles; known models are {list(MODEL_ORDER)}")

    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=300, constrained_layout=True)
    for model in MODEL_ORDER:
        if model not in present:
            continue
        line = deciles[deciles["model"] == model].sort_values("decile")
        ax.plot(line["decile"], line[value_column], label=MODEL_LABELS[model], **MODEL_STYLES[model])
    style_axis(ax, xlabel=DECILE_XLABEL, ylabel=ylabel, title=title)
    ax.set_xticks(range(1, 11))
    # Outside the axes: with seven lines there is no corner the legend would not cover.
    ax.legend(frameon=True, framealpha=0.9, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    if caption:
        fig.supxlabel(textwrap.fill(caption, width=105), fontsize=7.5)
    paths = save_figure_as_publication_formats(fig, figure_path, formats=formats)
    plt.close(fig)
    return paths


__all__ = ["DECILE_XLABEL", "FIT_MODELS", "MODEL_LABELS", "MODEL_ORDER", "MODEL_STYLES", "score_decile_trend_figure"]
