"""Tests for biomechanical_model/plot_filter_spectral_check.py."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from biomechanical_model.plot_filter_spectral_check import (FINGER_MARKERS, FINGERS, collect,
                                                            cutoff_lower_bound, lowpass_gain,
                                                            plot_spectral_check)
from examples.load_kinematics import KIN_FS

F = np.arange(401) * 0.125  # Welch frequency grid of an 8 s window at 100 Hz


def test_lowpass_gain_is_one_half_at_the_cutoff():
    assert lowpass_gain(np.array([0.0, 4.0]), 4.0) == pytest.approx([1.0, 0.5])


def test_cutoff_lower_bound_recovers_the_cutoff_of_filtered_white_noise():
    sigma = 1.0
    psd = 2 * sigma ** 2 / KIN_FS * lowpass_gain(F, 20.0) ** 2

    assert cutoff_lower_bound(F, psd[np.newaxis, :], sigma) == pytest.approx([20.0])


def test_cutoff_lower_bound_is_infinite_when_the_spectrum_reaches_the_noise_level():
    sigma = 1.0
    psd = np.full((1, len(F)), 2 * sigma ** 2 / KIN_FS)

    assert np.isinf(cutoff_lower_bound(F, psd, sigma)).all()


def test_plot_spectral_check_returns_two_panels():
    rng = np.random.default_rng(1)
    angle_psd = {"05": rng.random((3, len(F))) + 0.1, "075": rng.random((3, len(F))) + 0.1}

    fig = plot_spectral_check(F, angle_psd, rng.random((5, len(F))) + 1e-6)

    assert len(fig.get_axes()) == 2


def test_collect_real_participant(dataset_root):
    f, angle_psd, marker_psd = collect(dataset_root, ["Sub017"])

    assert f == pytest.approx(F)
    # 8 tasks x 3 repetitions per frequency, except Sub017 task 3 at 0.50 Hz, rep 1
    assert len(angle_psd["05"]) == 23 * len(FINGERS)
    assert len(angle_psd["075"]) == 24 * len(FINGERS)
    assert marker_psd.shape == (47 * 3 * len(FINGER_MARKERS), len(F))
