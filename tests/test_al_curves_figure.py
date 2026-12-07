"""The loss-curve figure of src.figures.al_curves: log and linear axes, reference line."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from src.figures import al_curves


def _curves():
    epochs = np.arange(10)
    frame = pd.DataFrame({"cumulative_epoch": epochs, "train_loss": 0.006 - 1e-5 * epochs,
                          "val_loss": 0.008 - 2e-5 * epochs})
    boundaries = pd.DataFrame({"cycle": [1, 2], "cumulative_epoch": [-0.5, 4.5], "n_train": [100, 120]})
    return {"a": frame, "b": frame * [1, 1.01, 1.02]}, boundaries


@pytest.mark.parametrize("log_y", [True, False])
def test_training_curves_figure_writes_three_formats(tmp_path, monkeypatch, log_y):
    scales, references = [], []
    real_close = al_curves.plt.close

    def spy(fig):
        scales.extend(ax.get_yscale() for ax in fig.axes)
        references.extend(line.get_label() for line in fig.axes[1].get_lines())
        real_close(fig)

    monkeypatch.setattr(al_curves.plt, "close", spy)
    curves, boundaries = _curves()
    paths = al_curves.training_curves_figure(curves, boundaries, str(tmp_path / "loss"), log_y=log_y,
                                             val_reference=(0.00826, "starting model"))
    assert sorted(p.suffix for p in paths) == [".pdf", ".png", ".svg"]
    assert all(p.exists() for p in paths)
    assert scales == ["log" if log_y else "linear"] * 2
    assert "starting model" in references
