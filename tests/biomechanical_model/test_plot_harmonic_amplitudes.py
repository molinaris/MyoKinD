"""Tests for biomechanical_model/plot_harmonic_amplitudes.py."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from biomechanical_model.aggregate_kinematic_metrics import process_trial
from biomechanical_model.plot_harmonic_amplitudes import (FINGERS, HARMONICS, Y_MAX, Y_MIN, collect,
                                                          harmonic_amplitudes, plot_harmonics)
from examples.load_kinematics import KIN_FS


def _synthetic_angle(f_task: float, harmonic_2_percent: float) -> np.ndarray:
    t = np.arange(int(35 * KIN_FS)) / KIN_FS
    return (40 * np.sin(2 * np.pi * f_task * t)
            + 40 * harmonic_2_percent / 100 * np.sin(2 * np.pi * 2 * f_task * t))


@pytest.mark.parametrize("f_task", [0.50, 0.75])
def test_harmonic_amplitudes_recovers_a_known_second_harmonic(f_task):
    amps = harmonic_amplitudes(_synthetic_angle(f_task, harmonic_2_percent=10), f_task)

    assert 100 * amps[2] / amps[1] == pytest.approx(10, abs=0.1)
    # absent harmonics only pick up spectral leakage from the per-segment linear detrend
    assert all(100 * amps[h] / amps[1] < 0.5 for h in range(3, 11))


def test_plot_harmonics_returns_two_panels_with_the_fixed_y_range():
    rows = [{"frequency": freq, "excluded_power_share_percent": 0.5,
             **{f"h{h}_percent": 10 / h for h in HARMONICS}}
            for freq in ("05", "075") for _ in range(5)]

    fig = plot_harmonics(pd.DataFrame(rows))

    assert len(fig.get_axes()) == 2
    assert all(ax.get_ylim() == (Y_MIN, Y_MAX) for ax in fig.get_axes())


def test_collect_real_participant(dataset_root):
    df = collect(dataset_root, ["Sub017"])

    assert len(df) == 47 * len(FINGERS)  # Sub017 task 3, 0.50 Hz, rep 1 is excluded
    assert df["excluded_power_share_percent"].between(0, 100).all()
    assert (df["thdn_change_points"] >= 0).all()


def test_thdn_2_5_matches_the_biomechanical_pipeline(dataset_root):
    df = collect(dataset_root, ["Sub017"])
    trial = df[(df["task"] == "6") & (df["frequency"] == "05") & (df["repetition"] == 0)]

    reference = process_trial(dataset_root, "Sub017", "6", "05", 0).set_index("finger")["thdn_percent"]

    assert trial.set_index("finger")["thdn_2_5_percent"].to_dict() == pytest.approx(reference.to_dict(), abs=1e-9)
