"""Tests for biomechanical_model/plot_thdn_decomposition.py."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from biomechanical_model.aggregate_kinematic_metrics import process_trial
from biomechanical_model.plot_thdn_decomposition import (COMPONENTS, FINGERS, Y_MAX, Y_MIN, collect,
                                                         frequency_ratios, plot_decomposition)


def _trial_rows(frequency: str, h: float, a1_max: float, participant: str = "Sub001", task: str = "1") -> list[dict]:
    return [
        {"participant": participant, "task": task, "frequency": frequency, "repetition": rep, "finger": finger,
         "h": h, "a1_max": a1_max, "thdn": 100 * h / a1_max}
        for rep in (0, 1, 2) for finger in FINGERS
    ]


def test_frequency_ratios_are_one_when_both_frequencies_are_equal():
    df = pd.DataFrame(_trial_rows("05", h=3, a1_max=30) + _trial_rows("075", h=3, a1_max=30))

    ratios = frequency_ratios(df)

    assert len(ratios) == len(FINGERS)
    assert ratios[COMPONENTS].to_numpy() == pytest.approx(1.0)


def test_thdn_ratio_equals_h_ratio_divided_by_a1_max_ratio():
    df = pd.DataFrame(_trial_rows("05", h=4, a1_max=30) + _trial_rows("075", h=3, a1_max=33))

    ratios = frequency_ratios(df)

    assert ratios["h"].to_numpy() == pytest.approx(0.75)
    assert ratios["a1_max"].to_numpy() == pytest.approx(1.1)
    assert ratios["thdn"].to_numpy() == pytest.approx((ratios["h"] / ratios["a1_max"]).to_numpy())


def test_frequency_ratios_drop_conditions_missing_one_frequency():
    df = pd.DataFrame(_trial_rows("05", h=3, a1_max=30) + _trial_rows("075", h=3, a1_max=30)
                      + _trial_rows("05", h=3, a1_max=30, task="2"))

    assert set(frequency_ratios(df)["task"]) == {"1"}


def test_plot_decomposition_returns_one_axis_with_the_fixed_y_range():
    ratios = pd.DataFrame([{"participant": "Sub001", "task": "1", "finger": finger, "thdn": 0.8, "h": 0.83,
                            "a1_max": 1.03} for finger in FINGERS])

    fig = plot_decomposition(ratios)

    assert len(fig.get_axes()) == 1
    assert fig.get_axes()[0].get_ylim() == (Y_MIN, Y_MAX)


def test_collect_thdn_matches_the_biomechanical_pipeline(dataset_root):
    df = collect(dataset_root, ["Sub017"])
    trial = df[(df["task"] == "6") & (df["frequency"] == "05") & (df["repetition"] == 0)].set_index("finger")

    reference = process_trial(dataset_root, "Sub017", "6", "05", 0).set_index("finger")["thdn_percent"]

    assert len(df) == 47 * len(FINGERS)  # Sub017 task 3, 0.50 Hz, rep 1 is excluded
    assert trial["thdn"].to_dict() == pytest.approx(reference.to_dict(), abs=1e-9)
    assert np.allclose(trial["thdn"], 100 * trial["h"] / trial["a1_max"])
