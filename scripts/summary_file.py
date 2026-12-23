"""results/summary.csv: one row per label, workload and concurrency, with the median, lowest and highest
of the repeated runs.

Both harnesses write to it, so it has one fixed set of columns. A chat row leaves the agent columns
empty, and an agent row leaves the chat ones empty. Every machine's copy must have the same
header, because rows from one are appended to another's without their header.
"""

import csv
from pathlib import Path

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
SUMMARY_PATH = PROJECT_DIRECTORY / "results" / "summary.csv"

METRIC_NAMES = (
    # Both workloads
    "output_tokens_per_second",  # chat only: an agent replay spends most of its time in tool gaps
    "tpot_median_ms",
    "tpot_p99_ms",
    # Chat
    "ttft_median_ms",
    "ttft_p99_ms",
    # Agent replay
    "step_time_median_ms",
    "step_time_p99_ms",
    "resume_ttft_median_ms",
    "resume_ttft_p99_ms",
    "prefix_cache_hit_rate",
)
SUMMARY_COLUMNS = [
    "label",
    "workload",
    "concurrency",
    "requests",
    "runs",
    *(f"{name}{suffix}" for name in METRIC_NAMES for suffix in ("", "_lowest", "_highest")),
    "results_folder",
]


def append_to_summary_file(rows: list[dict], summary_path: Path = SUMMARY_PATH) -> None:
    # On the pod only env/ and scripts/ are copied, so results/ may not exist yet.
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    is_new_file = not summary_path.exists()
    if not is_new_file:
        with summary_path.open(newline="") as summary_file:
            header = next(csv.reader(summary_file))
        if header != SUMMARY_COLUMNS:
            raise SystemExit(
                f"{summary_path} has different columns from scripts/summary_file.py, so new rows would "
                "land under the wrong names. Bring the file up to date first."
            )
    with summary_path.open("a", newline="") as summary_file:
        # A metric a row doesn't have is left empty. A name that isn't a column is an error.
        writer = csv.DictWriter(summary_file, fieldnames=SUMMARY_COLUMNS, restval="")
        if is_new_file:
            writer.writeheader()
        writer.writerows(rows)
