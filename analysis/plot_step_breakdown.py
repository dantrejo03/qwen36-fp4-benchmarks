"""Draws docs/images/step-breakdown.svg, the README's time-breakdown chart, from
results/profiles/step_breakdown.csv. Run analysis/step_breakdown.py first.

    python3 analysis/plot_step_breakdown.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
BREAKDOWN_PATH = PROJECT_DIRECTORY / "results" / "profiles" / "step_breakdown.csv"
CHART_PATH = PROJECT_DIRECTORY / "docs" / "images" / "step-breakdown.svg"

BARS = {
    "fp4-marlin/capture.1": "Chat, 1 request",
    "fp4-marlin/capture.2": "Chat, 8 requests",
    "fp4-marlin/capture.3": "Chat, 16 requests",
    "fp4-marlin/agent.1": "Agent, 1 session",
    "fp4-marlin/agent-8-sessions.1": "Agent, 8 sessions",
}
AGENT_BARS_START_AT = 3  # a wider gap separates the two workloads

# Seven groups, because more colors than this can't be told apart. The README's table has every part.
# (group, fill, label color, parts)
GROUPS = [
    ("Routed experts, matmuls", "#257de0", "#ffffff", ["routed experts, matmuls"]),
    ("Shared expert", "#f47230", "#ffffff", ["shared expert"]),
    ("Gated DeltaNet", "#00b894", "#ffffff", ["Gated DeltaNet, projections", "Gated DeltaNet, the rest"]),
    ("Attention", "#f2a600", "#0b0b0b", ["attention, projections", "attention, the rest"]),
    ("Expert routing", "#ee7fac", "#ffffff", ["routed experts, routing and bookkeeping"]),
    ("lm_head", "#008a17", "#ffffff", ["lm_head"]),
    (
        "Norms, sampling, idle",
        "#c2c2c2",
        "#0b0b0b",
        ["norms and residual adds", "sampling and step setup", "GPU idle"],
    ),
]
PRIMARY_TEXT, SECONDARY_TEXT = "#191919", "#666666"
SMALLEST_LABELED_SHARE = 0.05
GAP_BETWEEN_SEGMENTS = 0.003


def draw_chart() -> plt.Figure:
    microseconds = defaultdict(dict)
    with BREAKDOWN_PATH.open() as file:
        for row in csv.DictReader(file):
            microseconds[row["capture"]][row["part"]] = float(row["microseconds_per_step"])
    grouped_parts = [part for *_, parts in GROUPS for part in parts]

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "svg.hashsalt": "step-breakdown"})
    figure, axes = plt.subplots(figsize=(9.6, 4.5))
    axes.set_xlim(-0.21, 1.12)
    axes.axis("off")
    for index, (capture, bar_name) in enumerate(BARS.items()):
        parts = microseconds[capture]
        if sorted(parts) != sorted(grouped_parts):
            raise ValueError(f"{capture}: the chart's groups don't cover its parts exactly")
        step_time = sum(parts.values())
        y = -index - (0.45 if index >= AGENT_BARS_START_AT else 0)
        left = 0.0
        for _, fill, label_color, group_parts in GROUPS:
            share = sum(parts[part] for part in group_parts) / step_time
            width = share - GAP_BETWEEN_SEGMENTS
            axes.add_patch(Rectangle((left, y - 0.31), width, 0.62, color=fill, linewidth=0))
            if share >= SMALLEST_LABELED_SHARE:
                axes.text(left + 0.008, y, f"{share:.0%}", va="center", fontsize=9.5, color=label_color)
            left += share
        axes.text(-0.012, y, bar_name, ha="right", va="center", fontsize=10.5, color=PRIMARY_TEXT)
        axes.text(1.012, y, f"{step_time / 1000:.1f} ms", va="center", fontsize=10.5, color=PRIMARY_TEXT)
    axes.text(1.012, 0.55, "Step time", va="center", fontsize=9.5, color=SECONDARY_TEXT)
    axes.set_ylim(-len(BARS) - 0.05, 0.75)

    title = "Routed experts take over as the batch grows; agent sessions add attention time"
    subtitle = "Share of one decode step, FP4 with Marlin on one RTX PRO 6000. Prefill steps not included."
    figure.text(0.02, 0.955, title, fontsize=13, fontweight="bold", color=PRIMARY_TEXT)
    figure.text(0.02, 0.905, subtitle, fontsize=10, color=SECONDARY_TEXT)
    figure.legend(
        [Rectangle((0, 0), 1, 1, color=fill, linewidth=0) for _, fill, *_ in GROUPS],
        [name for name, *_ in GROUPS],
        loc="upper left",
        bbox_to_anchor=(0.012, 0.885),
        ncol=7,
        frameon=False,
        fontsize=9,
        labelcolor=SECONDARY_TEXT,
        handlelength=0.9,
        handleheight=0.9,
        handletextpad=0.4,
        columnspacing=1.1,
    )
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.0, top=0.81)
    return figure


if __name__ == "__main__":
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    draw_chart().savefig(CHART_PATH, facecolor="#ffffff", metadata={"Date": None})
    print(f"Saved {CHART_PATH.relative_to(PROJECT_DIRECTORY)}")
