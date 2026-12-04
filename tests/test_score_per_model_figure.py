"""Synthetic, CPU-only tests for :mod:`src.figures.score_per_model`."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from src.figures.score_per_model import MODEL_LABELS, MODEL_ORDER, MODEL_STYLES, score_decile_trend_figure


def _deciles(models=MODEL_ORDER) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [{"model": m, "decile": d, "median_gpr_2_2": 99 - 0.4 * d - i + rng.normal(0, 0.1),
             "median_mape": 5 + 0.3 * d + i, "n": 745}
            for i, m in enumerate(models) for d in range(1, 11)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("column", ["median_gpr_2_2", "median_mape"])
def test_both_formats_are_written(tmp_path, column):
    paths = score_decile_trend_figure(_deciles(), column, figure_path=str(tmp_path / f"trend_{column}"),
                                      ylabel="value", title="title", caption="A caption.")
    assert sorted(p.suffix for p in paths) == [".pdf", ".png"]
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_a_subset_of_models_is_drawn_and_bad_input_is_refused(tmp_path):
    paths = score_decile_trend_figure(_deciles(("C0", "adota")), "median_mape",
                                      figure_path=str(tmp_path / "subset"), ylabel="y", title="t",
                                      formats=("png",))
    assert [p.suffix for p in paths] == [".png"]
    with pytest.raises(ValueError, match="no column"):
        score_decile_trend_figure(_deciles(), "median_rde", figure_path=str(tmp_path / "x"), ylabel="y", title="t")
    with pytest.raises(ValueError, match="unknown model"):
        score_decile_trend_figure(_deciles(("C0", "v11")), "median_mape", figure_path=str(tmp_path / "x"),
                                  ylabel="y", title="t")


def test_every_model_has_a_label_and_its_own_colour():
    assert set(MODEL_LABELS) == set(MODEL_STYLES) == set(MODEL_ORDER)
    colours = [MODEL_STYLES[m]["color"] for m in MODEL_ORDER]
    assert len(set(colours)) == len(colours)
    assert MODEL_STYLES["pba"]["color"] == "0.55" and MODEL_STYLES["adota"]["color"] == "#d62728"
