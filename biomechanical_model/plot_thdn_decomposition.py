#!/usr/bin/env python3
"""Decomposition of the frequency effect on THDN into harmonic and fundamental terms.

Supplementary analysis of the biomechanical model. THDN is the quadratic sum
of harmonics 2-5 of a finger (H) divided by the largest fundamental amplitude
across the five fingers of the same trial (A1_max), so the lower THDN at
0.75 Hz can come from smaller harmonics, a larger A1_max, or both. For every
participant, task, and finger, H, A1_max, and THDN are averaged on a log scale
over repetitions, and the ratio between 0.75 Hz and 0.50 Hz is computed. The
amplitudes come from the same Welch PSD used by the biomechanical model (see
``harmonic_amplitudes`` in ``plot_harmonic_amplitudes.py``).

Parameters:
- Temporal trim: 5-40 s of each 45 s trial (biomechanical-model pipeline).
- Welch PSD: 8 s periodic Hamming window, no overlap, linear detrend, target
  bin +/- 1 bin.
- Ratio: 0.75 Hz / 0.50 Hz per participant, task, and finger; the terminal
  summary reports geometric means and the share of the THDN log ratio
  explained by H and by A1_max.

Usage:
    python plot_thdn_decomposition.py --root /path/to/Dataset --participants all
    python plot_thdn_decomposition.py --root /path/to/Dataset --participants all \
        --output thdn_decomposition --output-csv thdn_decomposition.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from biomechanical_model.estimate_kinematic_angles import (FINGERS, FREQ_CODE_TO_HZ, THDN_N_HARMONICS,  # noqa: E402
                                                           TRIM_END_S, TRIM_START_S)
from biomechanical_model.plot_harmonic_amplitudes import harmonic_amplitudes  # noqa: E402
from examples.load_hdsemg import trial_filename  # noqa: E402
from examples.load_kinematics import KIN_FS, load_angles_csv  # noqa: E402
from validation.hdsemg_quality import FREQUENCIES, REPETITIONS, TASKS  # noqa: E402
from validation.kinematic_quality import trim_signal  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
ALL_PARTICIPANTS = [f"Sub{n:03d}" for n in range(1, 22)]

COMPONENTS = ["thdn", "h", "a1_max"]
COMPONENT_LABELS = {"thdn": r"$\mathrm{THD}_{\mathrm{N}}$", "h": r"$H$ (harmonics 2–5)",
                    "a1_max": r"$A_{1,\max}$"}
COMPONENT_COLORS = {"thdn": "#7F7F7F", "h": "#A057E8", "a1_max": "#7BC235"}
BOX_WIDTH = 0.26
BOX_GAP = 0.02
Y_MIN = 0.2
Y_MAX = 1.65


def collect(root: Path, participants: list[str]) -> pd.DataFrame:
    """One row per trial and finger with H, A1_max, and THDN (%)."""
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
                    a1_max = max(a[1] for a in amps)
                    for finger, a in zip(FINGERS, amps):
                        h = np.sqrt(sum(a[k] ** 2 for k in range(2, THDN_N_HARMONICS + 1)))
                        rows.append({"participant": participant, "task": task, "frequency": freq,
                                     "repetition": rep, "finger": finger, "h": h, "a1_max": a1_max,
                                     "thdn": 100 * h / a1_max})
    return pd.DataFrame(rows)


def frequency_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Ratio 0.75 Hz / 0.50 Hz per participant, task, and finger (log mean over repetitions)."""
    logs = df.assign(**{c: np.log(df[c]) for c in COMPONENTS})
    means = logs.groupby(["participant", "task", "finger", "frequency"])[COMPONENTS].mean().unstack("frequency")
    means = means.dropna()
    ratios = pd.DataFrame({c: np.exp(means[(c, "075")] - means[(c, "05")]) for c in COMPONENTS})
    return ratios.reset_index()


def plot_decomposition(ratios: pd.DataFrame) -> Figure:
    """Box plots of the THDN, H, and A1_max ratios, grouped by finger."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for j, finger in enumerate(FINGERS):
        sub = ratios[ratios["finger"] == finger]
        for k, component in enumerate(COMPONENTS):
            color = COMPONENT_COLORS[component]
            ax.boxplot(sub[component].to_numpy(), positions=[j + (k - 1) * (BOX_WIDTH + BOX_GAP)],
                       widths=BOX_WIDTH, patch_artist=True, showfliers=False, zorder=2,
                       boxprops={"facecolor": color, "alpha": 0.6, "edgecolor": color},
                       medianprops={"color": "black", "linewidth": 1.2},
                       whiskerprops={"color": color}, capprops={"color": color})

    ax.axhline(1.0, color="0.35", linestyle="--", linewidth=1, zorder=1)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_xticks(range(len(FINGERS)))
    ax.set_xticklabels([finger.capitalize() for finger in FINGERS])
    ax.set_xlim(-0.5, len(FINGERS) - 0.5)
    ax.set_ylabel("Ratio 0.75 Hz / 0.50 Hz")
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(facecolor=COMPONENT_COLORS[c], alpha=0.6, edgecolor=COMPONENT_COLORS[c],
                     label=COMPONENT_LABELS[c]) for c in COMPONENTS]
    ax.legend(handles=handles, loc="upper center", ncol=3, fontsize=10, frameon=True, edgecolor="0.7",
              handlelength=1.2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig


def print_summary(ratios: pd.DataFrame) -> None:
    geometric = ratios.groupby("finger")[COMPONENTS].apply(lambda x: np.exp(np.log(x).mean())).loc[FINGERS]
    print(f"Geometric-mean ratio 0.75 Hz / 0.50 Hz (n = {len(ratios) // len(FINGERS)} per finger):")
    print(geometric.round(3).to_string())
    log_mean = np.log(ratios[COMPONENTS]).mean()
    print(f"All fingers: THDN {np.exp(log_mean['thdn']):.3f}, H {np.exp(log_mean['h']):.3f}, "
          f"A1_max {np.exp(log_mean['a1_max']):.3f}")
    print(f"Share of the THDN log ratio: H {100 * log_mean['h'] / log_mean['thdn']:.1f}%, "
          f"A1_max {-100 * log_mean['a1_max'] / log_mean['thdn']:.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Dataset root (contains SubXXX/)")
    parser.add_argument("--participants", nargs="+", required=True, help="Participant IDs, or 'all'")
    parser.add_argument("--output", default="thdn_decomposition",
                        help="Figure file name without extension (saved as .png)")
    parser.add_argument("--output-csv", type=Path, default=None, help="Save the per participant-task-finger ratios")
    args = parser.parse_args()

    participants = ALL_PARTICIPANTS if args.participants == ["all"] else args.participants
    ratios = frequency_ratios(collect(args.root, participants))
    print_summary(ratios)
    if args.output_csv is not None:
        csv_path = SCRIPT_DIR / args.output_csv.name
        ratios.to_csv(csv_path, index=False)
        print(f"Results written to {csv_path}")

    fig = plot_decomposition(ratios)
    path = SCRIPT_DIR / f"{Path(args.output).stem}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Figure saved to {path}")


if __name__ == "__main__":
    main()
