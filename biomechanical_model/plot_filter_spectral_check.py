#!/usr/bin/env python3
"""Spectral check of the attenuation introduced by the Woltring filter.

Supplementary analysis of the biomechanical model. The marker trajectories of
the dataset were smoothed with a Woltring filter, which could attenuate the
harmonics included in THDN (up to 3.75 Hz, the 5th harmonic at 0.75 Hz). Two
panels are produced:

- (A) PSD of the joint angle of the five fingers (the same fingers on which
  THDN is computed) for the 0.50 Hz and 0.75 Hz tasks (median and
  25th-75th percentile), with the fundamental and harmonics 2-5 marked;
- (B) PSD of the finger-marker trajectories (median and 5th-95th percentile)
  together with the largest PSD that white measurement noise would keep after
  a sixth-order low-pass filter, 1 / (1 + (f / fc)^6), with fc = 3, 4, and
  6 Hz.

For each marker series, the lowest cut-off frequency compatible with its
spectrum between 20 and 45 Hz is also reported for several raw noise levels:
a filter with a lower cut-off could not leave the observed high-frequency
content.

Parameters:
- Temporal trim: 5-40 s of each 45 s trial (biomechanical-model pipeline).
- Welch PSD: 8 s periodic Hamming window, no overlap, linear detrend
  (same as THDN).
- Fingers: all five in every task.
- Marker series: x, y, and z of the 10 finger markers (wrist markers excluded).
- Raw noise for the bounds: sigma = 1 mm in the figure; 0.1, 0.5, and 1 mm in
  the terminal summary.

Usage:
    python plot_filter_spectral_check.py --root /path/to/Dataset --participants all
    python plot_filter_spectral_check.py --root /path/to/Dataset --participants all --output filter_spectral_check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from biomechanical_model.estimate_kinematic_angles import (FINGERS, FREQ_CODE_TO_HZ, THDN_N_HARMONICS,  # noqa: E402
                                                           THDN_WINDOW, THDN_WINDOW_S, TRIM_END_S,
                                                           TRIM_START_S)
from examples.load_hdsemg import trial_filename  # noqa: E402
from examples.load_kinematics import KIN_FS, MARKER_ORDER, load_angles_csv, load_trajectories_csv  # noqa: E402
from validation.hdsemg_quality import FREQUENCIES, REPETITIONS, TASKS  # noqa: E402
from validation.kinematic_quality import trim_signal  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
ALL_PARTICIPANTS = [f"Sub{n:03d}" for n in range(1, 22)]

FINGER_MARKERS = [marker for marker in MARKER_ORDER if marker not in ("MW", "LW")]
FILTER_ORDER = 6
CUTOFFS_HZ = [3, 4, 6]
CUTOFF_LINESTYLES = [":", "--", "-."]
NOISE_SIGMA_MM = 1.0
SUMMARY_SIGMAS_MM = [0.1, 0.5, 1.0]
BOUND_BAND_HZ = (20.0, 45.0)
FIFTH_HARMONIC_HZ = THDN_N_HARMONICS * FREQ_CODE_TO_HZ["075"]

FREQUENCY_LABELS = {"05": "0.50 Hz tasks", "075": "0.75 Hz tasks"}
PLOT_COLORS = {"05": "#FF8000", "075": "#0073E6"}
BOUND_COLOR = "#A057E8"
ANGLE_F_MAX = 6.0
ANGLE_BAND_PERCENTILES = (25, 75)
ANGLE_Y_LIM = (1e-5, 1e5)
MARKER_Y_LIM = (1e-9, 1e3)


def _psd(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nperseg = int(round(THDN_WINDOW_S * KIN_FS))
    return welch(signal, fs=KIN_FS, nperseg=nperseg, noverlap=0, detrend="linear", window=THDN_WINDOW)


def collect(root: Path, participants: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Frequency vector, angle PSDs of the five fingers by frequency code, and finger-marker PSDs."""
    f = None
    angle_psd = {freq: [] for freq in FREQUENCIES}
    marker_psd = []
    for participant in participants:
        for task in TASKS:
            for freq in FREQUENCIES:
                for rep in REPETITIONS:
                    name = trial_filename(participant, task, freq, rep)
                    kinematics = root / participant / "HandKinematics"
                    if not (kinematics / "Angles" / name).exists():
                        continue
                    angles = load_angles_csv(kinematics / "Angles" / name)
                    for finger in FINGERS:
                        f, pxx = _psd(trim_signal(angles[finger].to_numpy(float), KIN_FS, TRIM_START_S, TRIM_END_S))
                        angle_psd[freq].append(pxx)
                    if not (kinematics / "Trajectories" / name).exists():
                        continue
                    trajectories = load_trajectories_csv(kinematics / "Trajectories" / name)
                    for marker in FINGER_MARKERS:
                        for axis in ("x", "y", "z"):
                            signal = trim_signal(trajectories[f"{marker}_{axis}"].to_numpy(float), KIN_FS,
                                                 TRIM_START_S, TRIM_END_S)
                            marker_psd.append(_psd(signal)[1])
    return f, {freq: np.array(psd) for freq, psd in angle_psd.items()}, np.array(marker_psd)


def lowpass_gain(f: np.ndarray, fc: float) -> np.ndarray:
    """Amplitude gain of the zero-phase low-pass filter equivalent to a quintic smoothing spline."""
    return 1 / (1 + (f / fc) ** FILTER_ORDER)


def cutoff_lower_bound(f: np.ndarray, marker_psd: np.ndarray, sigma_mm: float) -> np.ndarray:
    """Lowest cut-off frequency compatible with each series' PSD in BOUND_BAND_HZ.

    White noise of standard deviation sigma_mm has a one-sided PSD of 2 * sigma^2 / fs;
    after filtering, its PSD cannot exceed that level times the squared gain.
    """
    band = (f >= BOUND_BAND_HZ[0]) & (f <= BOUND_BAND_HZ[1])
    gain = np.sqrt(marker_psd[:, band] / (2 * sigma_mm ** 2 / KIN_FS))
    with np.errstate(divide="ignore", invalid="ignore"):
        bound = np.where(gain < 1, f[band] / (1 / gain - 1) ** (1 / FILTER_ORDER), np.inf)
    return bound.max(axis=1)


def plot_spectral_check(f: np.ndarray, angle_psd: dict[str, np.ndarray], marker_psd: np.ndarray) -> Figure:
    """(A) Angle PSD of the five fingers by frequency; (B) marker PSD against low-pass bounds."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 4.2))

    median = {freq: np.median(psd, axis=0) for freq, psd in angle_psd.items()}
    shown = (f > 0) & (f <= ANGLE_F_MAX)
    for freq in FREQUENCIES:
        f_task = FREQ_CODE_TO_HZ[freq]
        low, high = np.percentile(angle_psd[freq], ANGLE_BAND_PERCENTILES, axis=0)
        ax_a.fill_between(f[shown], low[shown], high[shown], color=PLOT_COLORS[freq], alpha=0.2, linewidth=0)
        ax_a.semilogy(f[shown], median[freq][shown], color=PLOT_COLORS[freq], linewidth=1.4,
                      label=FREQUENCY_LABELS[freq])
        for harmonic in range(1, THDN_N_HARMONICS + 1):
            idx = int(np.argmin(np.abs(f - harmonic * f_task)))
            ax_a.plot(f[idx], 2.2 * high[idx], marker="v", markersize=5, color=PLOT_COLORS[freq],
                      linestyle="none")
    idx = int(np.argmin(np.abs(f - FIFTH_HARMONIC_HZ)))
    ratio = median["075"][idx] / median["05"][idx]
    ax_a.annotate(f"5th harmonic at 0.75 Hz\n{ratio:.0f}× the 0.50 Hz background",
                  xy=(f[idx], median["075"][idx]), xytext=(4.0, 60 * median["075"][idx]), fontsize=9,
                  arrowprops={"arrowstyle": "->", "color": "0.3", "linewidth": 0.8})
    ax_a.set_xlim(0, ANGLE_F_MAX)
    ax_a.set_ylim(*ANGLE_Y_LIM)
    ax_a.set_xlabel("Frequency (Hz)")
    ax_a.set_ylabel(r"Angle PSD ($\circ^2$/Hz)")
    ax_a.legend(frameon=True, edgecolor="0.7", fontsize=9, loc="upper right")
    ax_a.text(0.02, 0.98, "A)", transform=ax_a.transAxes, fontsize=12, fontweight="bold", va="top")

    shown = f > 0
    low, high = np.percentile(marker_psd, [5, 95], axis=0)
    ax_b.fill_between(f[shown], low[shown], high[shown], color="0.8", linewidth=0,
                      label="Observed, 5th–95th percentile")
    ax_b.semilogy(f[shown], np.median(marker_psd, axis=0)[shown], color="black", linewidth=1.4,
                  label="Observed, median")
    noise_psd = 2 * NOISE_SIGMA_MM ** 2 / KIN_FS
    for fc, linestyle in zip(CUTOFFS_HZ, CUTOFF_LINESTYLES):
        ax_b.semilogy(f[shown], noise_psd * lowpass_gain(f[shown], fc) ** 2, color=BOUND_COLOR,
                      linestyle=linestyle, linewidth=1.2, label=f"Max. filtered noise, $f_c$ = {fc} Hz")
    ax_b.axvline(FIFTH_HARMONIC_HZ, color="0.35", linestyle="--", linewidth=1)
    ax_b.set_xlim(0, KIN_FS / 2)
    ax_b.set_ylim(*MARKER_Y_LIM)
    ax_b.set_xlabel("Frequency (Hz)")
    ax_b.set_ylabel(r"Marker PSD (mm$^2$/Hz)")
    ax_b.legend(frameon=True, edgecolor="0.7", fontsize=8, loc="upper right")
    ax_b.text(0.11, 0.98, "B)", transform=ax_b.transAxes, fontsize=12, fontweight="bold", va="top")

    for ax in (ax_a, ax_b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def print_summary(f: np.ndarray, angle_psd: dict[str, np.ndarray], marker_psd: np.ndarray) -> None:
    idx = int(np.argmin(np.abs(f - FIFTH_HARMONIC_HZ)))
    median = {freq: np.median(psd, axis=0) for freq, psd in angle_psd.items()}
    print(f"Angle PSD, all five fingers: n = {len(angle_psd['05'])} (0.50 Hz), "
          f"{len(angle_psd['075'])} (0.75 Hz) finger-trials")
    print(f"Median angle PSD at {FIFTH_HARMONIC_HZ:.2f} Hz: 0.75 Hz tasks {median['075'][idx]:.3g}, "
          f"0.50 Hz tasks {median['05'][idx]:.3g} deg^2/Hz (ratio {median['075'][idx] / median['05'][idx]:.1f})")
    print(f"Marker PSD: n = {len(marker_psd)} coordinate series")
    for sigma in SUMMARY_SIGMAS_MM:
        bound = cutoff_lower_bound(f, marker_psd, sigma)
        print(f"  raw noise sigma = {sigma} mm: lowest compatible cut-off per series: "
              f"median {np.median(bound):.1f} Hz, 5th percentile {np.percentile(bound, 5):.1f} Hz, "
              f"min {bound.min():.1f} Hz (gain at {FIFTH_HARMONIC_HZ:.2f} Hz "
              f"{lowpass_gain(FIFTH_HARMONIC_HZ, bound.min()):.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Dataset root (contains SubXXX/)")
    parser.add_argument("--participants", nargs="+", required=True, help="Participant IDs, or 'all'")
    parser.add_argument("--output", default="filter_spectral_check",
                        help="Figure file name without extension (saved as .png)")
    args = parser.parse_args()

    participants = ALL_PARTICIPANTS if args.participants == ["all"] else args.participants
    f, angle_psd, marker_psd = collect(args.root, participants)
    print_summary(f, angle_psd, marker_psd)

    fig = plot_spectral_check(f, angle_psd, marker_psd)
    path = SCRIPT_DIR / f"{Path(args.output).stem}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Figure saved to {path}")


if __name__ == "__main__":
    main()
