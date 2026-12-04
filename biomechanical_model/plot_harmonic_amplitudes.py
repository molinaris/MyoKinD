#!/usr/bin/env python3
"""Distribution of harmonic amplitudes of the finger angle trajectories.

Supplementary quality analysis that justifies restricting THDN to the 2nd-5th
harmonics. For every trial and every finger, the amplitude of harmonics 1-10
of the task frequency is estimated from the same Welch PSD used by the
biomechanical model (5-40 s trim, 8 s Hamming window, no overlap, linear
detrend, target bin +/- 1 bin; see ``compute_thdn`` in
``validation/kinematic_quality.py``). Harmonics 2-10 are expressed as a
percentage of the fundamental and shown as box plots, one panel per
execution frequency.

Parameters:
- Temporal trim: 5-40 s of each 45 s trial (biomechanical-model pipeline).
- Welch PSD: 8 s periodic Hamming window (nperseg = nfft = 800 samples at
  100 Hz, 0.125 Hz resolution), no overlap.
- Fingers: all five in every task.

Usage:
    python plot_harmonic_amplitudes.py --root /path/to/Dataset --participants all
    python plot_harmonic_amplitudes.py --root /path/to/Dataset --participants all \
        --output harmonic_amplitudes --output-csv harmonic_amplitudes.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from biomechanical_model.estimate_kinematic_angles import (FINGERS, FREQ_CODE_TO_HZ, THDN_N_BINS,  # noqa: E402
                                                           THDN_N_HARMONICS, THDN_WINDOW, THDN_WINDOW_S,
                                                           TRIM_END_S, TRIM_START_S)
from examples.load_hdsemg import trial_filename  # noqa: E402
from examples.load_kinematics import KIN_FS, load_angles_csv  # noqa: E402
from validation.hdsemg_quality import FREQUENCIES, REPETITIONS, TASKS  # noqa: E402
from validation.kinematic_quality import _band_amplitude, trim_signal  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
ALL_PARTICIPANTS = [f"Sub{n:03d}" for n in range(1, 22)]

MAX_HARMONIC = 10
HARMONICS = list(range(2, MAX_HARMONIC + 1))
EXCLUDED_HARMONICS = list(range(THDN_N_HARMONICS + 1, MAX_HARMONIC + 1))

Y_MIN = -8.0   # room below 0 for the "excluded" label
Y_MAX = 55.0
Y_TICK_MAX = 40.0

FREQUENCY_LABELS = {"05": "0.50 Hz", "075": "0.75 Hz"}
PLOT_COLORS = {"05": "#FF8000", "075": "#0073E6"}


def harmonic_amplitudes(signal: np.ndarray, f_task: float) -> dict[int, float]:
    """Amplitude of harmonics 1..MAX_HARMONIC (same PSD and band as compute_thdn)."""
    nperseg = int(round(THDN_WINDOW_S * KIN_FS))
    f, pxx = welch(signal, fs=KIN_FS, nperseg=nperseg, noverlap=0, detrend="linear", window=THDN_WINDOW)
    delta_f = KIN_FS / nperseg
    return {h: _band_amplitude(pxx, int(np.argmin(np.abs(f - h * f_task))), THDN_N_BINS, delta_f)
            for h in range(1, MAX_HARMONIC + 1)}


def _thdn(amps: dict[int, float], max_fundamental: float, harmonics: list[int]) -> float:
    return 100 * np.sqrt(sum(amps[h] ** 2 for h in harmonics)) / max_fundamental


def collect(root: Path, participants: list[str]) -> pd.DataFrame:
    """One row per trial and finger (all five, as in THDN), with harmonics 2-10 as
    % of the fundamental and THDN computed with harmonics 2-5 and 2-10."""
    rows = []
    for participant in participants:
        for task in TASKS:
            for freq in FREQUENCIES:
                for rep in REPETITIONS:
                    path = root / participant / "HandKinematics" / "Angles" / trial_filename(participant, task, freq, rep)
                    if not path.exists():
                        continue
                    angles = trim_signal(load_angles_csv(path)[FINGERS].to_numpy(float), KIN_FS,
                                         TRIM_START_S, TRIM_END_S)
                    amps = [harmonic_amplitudes(angles[:, j], FREQ_CODE_TO_HZ[freq]) for j in range(len(FINGERS))]
                    max_fundamental = max(a[1] for a in amps)
                    for finger, a in zip(FINGERS, amps):
                        rows.append({"participant": participant, "task": task, "frequency": freq,
                                     "repetition": rep, "finger": finger,
                                     **{f"h{h}_percent": 100 * a[h] / a[1] for h in HARMONICS},
                                     "thdn_2_5_percent": _thdn(a, max_fundamental, HARMONICS[:THDN_N_HARMONICS - 1]),
                                     "thdn_2_10_percent": _thdn(a, max_fundamental, HARMONICS)})
    df = pd.DataFrame(rows)
    power = df[[f"h{h}_percent" for h in HARMONICS]] ** 2
    excluded = df[[f"h{h}_percent" for h in EXCLUDED_HARMONICS]] ** 2
    df["excluded_power_share_percent"] = 100 * excluded.sum(axis=1) / power.sum(axis=1)
    df["thdn_change_points"] = df["thdn_2_10_percent"] - df["thdn_2_5_percent"]
    return df


def plot_harmonics(df: pd.DataFrame) -> Figure:
    """Box plots of harmonics 2-10 (% of fundamental), one panel per frequency."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, freq, letter in zip(axes, FREQUENCIES, "AB"):
        sub = df[df["frequency"] == freq]
        data = [sub[f"h{h}_percent"].to_numpy() for h in HARMONICS]
        color = PLOT_COLORS[freq]

        ax.axvspan(THDN_N_HARMONICS + 0.5, MAX_HARMONIC + 0.6, color="0.92", zorder=0)
        ax.axvline(THDN_N_HARMONICS + 0.5, color="0.35", linestyle="--", linewidth=1, zorder=1)
        ax.boxplot(data, positions=HARMONICS, widths=0.6, patch_artist=True, zorder=2, showfliers=False,
                   boxprops={"facecolor": color, "alpha": 0.6, "edgecolor": color},
                   medianprops={"color": "black", "linewidth": 1.2},
                   whiskerprops={"color": color}, capprops={"color": color})

        share = sub["excluded_power_share_percent"]
        ax.text(0.97, 0.96, f"Harmonics {EXCLUDED_HARMONICS[0]}–{EXCLUDED_HARMONICS[-1]}:\n"
                            f"{share.median():.2f}% of harmonic power\n(median; mean {share.mean():.2f}%)",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "0.7", "boxstyle": "round,pad=0.3"})
        ax.text(THDN_N_HARMONICS + 0.6, Y_MIN / 2, r"excluded from $\mathrm{THD}_{\mathrm{N}}$",
                ha="left", va="center", fontsize=8, color="0.35")

        ax.set_ylim(Y_MIN, Y_MAX)
        ax.set_yticks(np.arange(0, Y_TICK_MAX + 1, 10))
        ax.set_xticks(HARMONICS)
        ax.set_xlim(1.4, MAX_HARMONIC + 0.6)
        ax.set_xlabel("Harmonic order")
        ax.grid(axis="y", which="major", color="0.85", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.02, 0.96, f"{letter}) {FREQUENCY_LABELS[freq]}", transform=ax.transAxes,
                fontsize=12, fontweight="bold", va="top")

    axes[0].set_ylabel("Amplitude (% of fundamental)")
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Dataset root (contains SubXXX/)")
    parser.add_argument("--participants", nargs="+", required=True, help="Participant IDs, or 'all'")
    parser.add_argument("--output", default="harmonic_amplitudes",
                        help="Figure file name without extension (saved as .png)")
    parser.add_argument("--output-csv", type=Path, default=None, help="Save the per finger-trial table")
    args = parser.parse_args()

    participants = ALL_PARTICIPANTS if args.participants == ["all"] else args.participants
    df = collect(args.root, participants)

    for freq in FREQUENCIES:
        sub = df[df["frequency"] == freq]
        share = sub["excluded_power_share_percent"]
        print(f"{FREQUENCY_LABELS[freq]}: n = {len(sub)} finger-trials")
        for h in HARMONICS:
            print(f"  harmonic {h:2d}: median {sub[f'h{h}_percent'].median():6.2f}% of fundamental")
        print(f"  harmonics {EXCLUDED_HARMONICS[0]}-{EXCLUDED_HARMONICS[-1]} share of harmonic power: "
              f"median {share.median():.2f}%, mean {share.mean():.2f}%, p95 {share.quantile(0.95):.2f}%")
        change = sub["thdn_change_points"]
        print(f"  THDN with harmonics 2-5: median {sub['thdn_2_5_percent'].median():.2f}%; "
              f"change if harmonics 2-10 were used: median {change.median():.3f}, "
              f"p95 {change.quantile(0.95):.3f}, max {change.max():.3f} percentage points")
    if args.output_csv is not None:
        csv_path = SCRIPT_DIR / args.output_csv.name
        df.to_csv(csv_path, index=False)
        print(f"Results written to {csv_path}")

    fig = plot_harmonics(df)
    path = SCRIPT_DIR / f"{Path(args.output).stem}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Figure saved to {path}")


if __name__ == "__main__":
    main()
