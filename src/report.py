"""Stage 6: report - a histogram and result files.

Outputs (in results/):
    sharpe_hist.png   histogram of all annual Sharpe ratios, with lines for
                      the best rule and the expected maximum under noise (SR0)
    rule_stats.csv    one row per rule: name, Sharpe, skew, kurtosis, ...
    dsr_report.json   the numbers behind the final verdict
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

# Colors (light theme). Bars are one series, so one color is enough.
BAR = "#257de0"         # blue
BEST = "#f47230"        # orange - the best rule
SR0 = "#6a4ce2"         # violet - expected max under noise
BENCH = "#666666"       # gray - buy-and-hold, only for context
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"


def plot_sharpe_histogram(annual_sharpes, best_sharpe, sr0_annual, path,
                          dsr=None, benchmark_sharpe=None, bins=50):
    """Histogram of annual Sharpe ratios with vertical reference lines.

    annual_sharpes:   annual Sharpe of every rule.
    best_sharpe:      annual Sharpe of the best rule.
    sr0_annual:       expected max Sharpe under noise, annualized.
    dsr:              optional, shown in the subtitle.
    benchmark_sharpe: optional, e.g. buy-and-hold, drawn as a gray line.
    """
    n = len(annual_sharpes)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)

    ax.hist(annual_sharpes, bins=bins, color=BAR, edgecolor="white", linewidth=1.0, zorder=2)

    # Reference lines. Best and SR0 can be very close, so their labels go on
    # opposite sides: SR0 to the left of its line, best rule to the right.
    top = ax.get_ylim()[1]
    ax.axvline(sr0_annual, color=SR0, linewidth=2, linestyle="--", zorder=3)
    ax.text(sr0_annual - 0.01, top * 0.97, f"Expected max\nunder noise (SR0)\n{sr0_annual:.2f}",
            color=TEXT, ha="right", va="top", fontsize=9)
    ax.axvline(best_sharpe, color=BEST, linewidth=2, zorder=3)
    ax.text(best_sharpe + 0.01, top * 0.97, f"Best rule\n{best_sharpe:.2f}",
            color=TEXT, ha="left", va="top", fontsize=9)
    if benchmark_sharpe is not None:
        # Shorter line, so it does not cross the labels at the top.
        ax.axvline(benchmark_sharpe, ymax=0.6, color=BENCH, linewidth=1.5, linestyle=":", zorder=3)
        ax.text(benchmark_sharpe, top * 0.62, f"Buy-and-hold\n{benchmark_sharpe:.2f}",
                color=TEXT_2, ha="center", va="bottom", fontsize=9)

    # Leave room on the right so labels are not cut off.
    right = max(best_sharpe, sr0_annual, benchmark_sharpe or best_sharpe)
    ax.set_xlim(right=right + 0.2)

    title = f"The best of {n} random rules is about as good as luck predicts"
    subtitle = "Annual Sharpe ratio of every rule (after costs)"
    if dsr is not None:
        subtitle += f"   |   Deflated Sharpe Ratio of the best rule: {dsr:.2f} (need 0.95)"
    suptitle = fig.suptitle(title, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    ax.set_title(subtitle, loc="left", fontsize=10, color=TEXT_2, pad=10)

    ax.set_xlabel("Annual Sharpe ratio", color=TEXT_2)
    ax.set_ylabel("Number of rules", color=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, length=0)

    fig.tight_layout()
    suptitle.set_x(ax.get_position().x0)  # start the title where the plot starts
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def save_results(stats, report, out_dir="results"):
    """Save the per-rule table (CSV) and the DSR numbers (JSON)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out_dir / "rule_stats.csv", float_format="%.6f")
    with open(out_dir / "dsr_report.json", "w") as f:
        json.dump(report, f, indent=2, default=float)  # default=float handles numpy numbers
    return out_dir
