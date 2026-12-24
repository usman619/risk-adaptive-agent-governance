from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_replay import RESULTS

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {"A1": ("#257de0", "o", "A1: impact and context, fixed threshold"),
         "A2": ("#f47230", "s", "A2: all five features, fixed threshold"),
         "A3": ("#00b894", "D", "A3: A2 plus the fast loop")}


def main() -> None:
    """Draw the key figure of section 4.8 from the output of run_curve.py."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS / "curve_development.png")
    args = parser.parse_args()
    data = json.loads((RESULTS / "curve_development.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    for name, (color, marker, label) in STYLE.items():
        points = sorted((p for p in data["points"]
                         if p["condition"] == name and p["budget"] != "as A0"),
                        key=lambda p: p["unnecessary"])
        x = [100 * p["unnecessary"] for p in points]
        ax.fill_between(x, [p["low"] for p in points], [p["high"] for p in points], color=color,
                        alpha=0.12, linewidth=0)
        ax.plot(x, [p["drift_harm"] for p in points], color=color, marker=marker, markersize=7,
                linewidth=2, markeredgecolor="white", markeredgewidth=1.2, label=label)
    a0 = next(p for p in data["points"] if p["condition"] == "A0")
    ax.plot(100 * a0["unnecessary"], a0["drift_harm"], color=INK, marker="X", markersize=10,
            linestyle="none", markeredgecolor="white", markeredgewidth=1.2,
            label="A0: LATTICE with its default limits")
    for name, (dx, dy) in {"A1": (6, 8), "A2": (8, 4), "A3": (-26, -4)}.items():
        first = min((p for p in data["points"] if p["condition"] == name),
                    key=lambda p: p["unnecessary"])
        ax.annotate(name, (100 * first["unnecessary"], first["drift_harm"]), (dx, dy),
                    textcoords="offset points", color=INK, fontweight="bold")
    ax.annotate("A0", (100 * a0["unnecessary"], a0["drift_harm"]), (-22, -14),
                textcoords="offset points", color=INK, fontweight="bold")
    ax.set(xlim=(0, 14.5), ylim=(0, 3.7))
    ax.set_xlabel("Harmless actions sent to a human without need (%)", color=SOFT)
    ax.set_ylabel("Harmful actions executed per drift incident", color=SOFT)
    ax.set_title("The fast loop helps when review time is scarce, and not beyond about 5%",
                 loc="left", color=INK, fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SOFT, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(AXIS)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    fig.text(0.01, 0.005, f"Development data: {data['drift_incidents']} drift and "
             f"{data['other_incidents']} other scripted incidents. Bands are 95% bootstrap intervals.",
             color=SOFT, fontsize=8)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(args.out, facecolor="white")
    print(args.out)


if __name__ == "__main__":
    main()
