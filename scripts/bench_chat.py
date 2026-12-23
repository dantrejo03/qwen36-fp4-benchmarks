"""Measure chat speed at several concurrency levels, with vLLM's own benchmark.

Start one server first, then give the results a label and a new folder:
    python3 scripts/bench_chat.py --label fp4-marlin --results-folder results/raw/<date>-fp4-marlin-chat

"vllm bench serve" sends the requests and times them. At concurrency 16 it keeps 16 requests going, and
sends a new one each time one finishes. This script decides what it sends, checks each run, and
summarizes the repeats:

1. Settings come from env/bench.env, so every server gets exactly the same work.
2. It goes through all the levels once, then again, three times in total. If the GPU slowly heats up or
   slows down, that shows up as a difference between repeats instead of making one level look bad.
3. A run where the server did different work than intended stops the script (see find_problems).
4. Each level gets one row in results/summary.csv: the median of the three runs, the lowest and the
   highest.

What the numbers mean:
- output tokens/s: the whole server's speed, all requests together.
- TPOT (time per output token): the wait between tokens that one user sees. This is decode.
- TTFT (time to first token): the wait before the first token. This is queueing plus prefill.

Check the calculations with:
    python3 scripts/test_bench_chat.py
"""

import argparse
import hashlib
import json
import shlex
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from summary_file import SUMMARY_PATH, append_to_summary_file

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_DIRECTORY / "env" / "bench.env"
CHAT_PROMPTS_PATH = PROJECT_DIRECTORY / "runs" / "chat_prompts.json"

# Our column name, then the name in the benchmark's own JSON.
REPORTED_METRICS = {
    "output_tokens_per_second": "output_throughput",
    "tpot_median_ms": "median_tpot_ms",
    "tpot_p99_ms": "p99_tpot_ms",
    "ttft_median_ms": "median_ttft_ms",
    "ttft_p99_ms": "p99_ttft_ms",
}
# p99 is the value that 1 request in 100 is slower than. With fewer requests it is just the slowest one.
MINIMUM_REQUESTS_FOR_P99 = 100
# The project's rule: flag a run this far from the median, but never drop it.
FLAGGED_DISTANCE_FROM_MEDIAN = 0.05


@dataclass
class ChatSettings:
    input_tokens: int
    output_tokens: int
    requests_by_concurrency: dict[int, int]
    run_count: int
    warmup_requests: int
    prompts_sha256: str


@dataclass
class ServerActivity:
    """What the server itself reported during one run."""

    most_requests_running: int
    prompt_tokens_from_cache: int
    preemptions: int


def read_chat_settings() -> ChatSettings:
    lines = shlex.split(SETTINGS_PATH.read_text(), comments=True)
    values = dict(line.split("=", 1) for line in lines)
    return ChatSettings(
        input_tokens=int(values["CHAT_INPUT_TOKENS"]),
        output_tokens=int(values["CHAT_OUTPUT_TOKENS"]),
        requests_by_concurrency={
            int(concurrency): int(request_count)
            for concurrency, request_count in (
                pair.split(":") for pair in values["CHAT_REQUESTS_BY_CONCURRENCY"].split()
            )
        },
        run_count=int(values["CHAT_RUN_COUNT"]),
        warmup_requests=int(values["CHAT_WARMUP_REQUESTS"]),
        prompts_sha256=values["CHAT_PROMPTS_SHA256"],
    )


def check_prompts(expected_sha256: str) -> None:
    if not CHAT_PROMPTS_PATH.exists():
        raise SystemExit(f"{CHAT_PROMPTS_PATH} is missing. Run: uv run scripts/build_chat_prompts.py")
    actual_sha256 = hashlib.sha256(CHAT_PROMPTS_PATH.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise SystemExit(
            f"The prompts' sha256 is {actual_sha256}, but env/bench.env says '{expected_sha256}'"
        )


def parse_server_metric(metrics_text: str, metric_name: str) -> int:
    """Read one number from the server's /metrics page, where a line looks like: name{labels} 64.0"""
    values = [
        float(line.rsplit(" ", 1)[1])
        for line in metrics_text.splitlines()
        if line.startswith(metric_name + "{")
    ]
    if not values:
        raise RuntimeError(f"The server's /metrics page has no {metric_name}")
    return int(sum(values))


def read_server_metric(client: httpx.Client, metric_name: str) -> int:
    response = client.get("/metrics")
    response.raise_for_status()
    return parse_server_metric(response.text, metric_name)


def benchmark_command(
    settings: ChatSettings, server_url: str, label: str, concurrency: int, result_path: Path
) -> list[str]:
    return [
        "vllm", "bench", "serve",
        "--base-url", server_url,
        "--label", label,
        # Our prompts are in ShareGPT's format. Without shuffling, every level uses the same list and
        # takes as many prompts from the top as it needs.
        "--dataset-name", "sharegpt",
        "--dataset-path", str(CHAT_PROMPTS_PATH),
        "--disable-shuffle",
        "--num-prompts", str(settings.requests_by_concurrency[concurrency]),
        "--max-concurrency", str(concurrency),
        "--num-warmups", str(settings.warmup_requests),
        # Every answer runs to exactly this length, even if the model wants to stop sooner.
        "--sharegpt-output-len", str(settings.output_tokens),
        "--ignore-eos",
        # Always take the most likely token. Otherwise the checkpoint's own sampling settings apply.
        "--temperature", "0",
        "--disable-tqdm",
        "--save-result",
        "--result-dir", str(result_path.parent),
        "--result-filename", result_path.name,
        "--metadata", f"prompts_sha256={settings.prompts_sha256}",
    ]  # fmt: skip


def run_benchmark(
    client: httpx.Client, command: list[str], result_path: Path
) -> tuple[dict, ServerActivity]:
    cached_tokens_before = read_server_metric(client, "vllm:prefix_cache_hits_total")
    preemptions_before = read_server_metric(client, "vllm:num_preemptions_total")
    most_requests_running = 0

    log_path = result_path.with_suffix(".log")
    with (
        log_path.open("w") as log_file,
        subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT) as process,
    ):
        # While the benchmark runs, ask the server once a second how many requests it is working on.
        while process.poll() is None:
            requests_running = read_server_metric(client, "vllm:num_requests_running")
            most_requests_running = max(most_requests_running, requests_running)
            time.sleep(1)
    if process.returncode != 0:
        raise SystemExit(f"The benchmark failed. See {log_path}")

    activity = ServerActivity(
        most_requests_running=most_requests_running,
        prompt_tokens_from_cache=(
            read_server_metric(client, "vllm:prefix_cache_hits_total") - cached_tokens_before
        ),
        preemptions=read_server_metric(client, "vllm:num_preemptions_total") - preemptions_before,
    )
    return json.loads(result_path.read_text()), activity


def find_problems(
    result: dict, activity: ServerActivity, settings: ChatSettings, concurrency: int
) -> list[str]:
    """Ways a run can finish without an error and still measure the wrong thing."""
    request_count = settings.requests_by_concurrency[concurrency]
    expected_input_tokens = request_count * settings.input_tokens
    expected_output_tokens = request_count * settings.output_tokens
    problems = []
    if result["completed"] != request_count:
        problems.append(f"only {result['completed']} of {request_count} requests finished")
    if result["total_input_tokens"] != expected_input_tokens:
        problems.append(
            f"the server read {result['total_input_tokens']:,} prompt tokens, not {expected_input_tokens:,}"
        )
    if result["total_output_tokens"] != expected_output_tokens:
        problems.append(
            f"the server wrote {result['total_output_tokens']:,} tokens, not {expected_output_tokens:,}"
        )
    if activity.prompt_tokens_from_cache != 0:
        problems.append(
            f"{activity.prompt_tokens_from_cache:,} prompt tokens came from the prefix cache, "
            "so part of the prefill was skipped"
        )
    if activity.preemptions != 0:
        problems.append(f"the KV cache filled up and {activity.preemptions} requests were paused")
    if activity.most_requests_running != concurrency:
        problems.append(
            f"the server ran at most {activity.most_requests_running} requests at once, not {concurrency}. "
            "Fewer means some had to wait, and more means something else is using the server"
        )
    return problems


def summarize(runs: list[dict], request_count: int) -> dict[str, float | None]:
    """The median, lowest and highest of each metric over the repeats of one level."""
    summary = {}
    for column_name, benchmark_name in REPORTED_METRICS.items():
        if "p99" in column_name and request_count < MINIMUM_REQUESTS_FOR_P99:
            median = lowest = highest = None
        else:
            values = [run[benchmark_name] for run in runs]
            median, lowest, highest = statistics.median(values), min(values), max(values)
        summary[column_name] = median
        summary[f"{column_name}_lowest"] = lowest
        summary[f"{column_name}_highest"] = highest
    return summary


def find_outlying_runs(runs: list[dict]) -> list[str]:
    messages = []
    for column_name in ("output_tokens_per_second", "tpot_median_ms"):
        values = [run[REPORTED_METRICS[column_name]] for run in runs]
        median = statistics.median(values)
        for run_number, value in enumerate(values, start=1):
            distance = value / median - 1
            if abs(distance) > FLAGGED_DISTANCE_FROM_MEDIAN:
                messages.append(f"run {run_number} {column_name} is {distance:+.1%} from the median")
    return messages


def main() -> None:
    settings = read_chat_settings()
    all_levels = ",".join(str(concurrency) for concurrency in settings.requests_by_concurrency)

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--label", required=True, help="a name for this server, such as fp4-marlin")
    parser.add_argument("--results-folder", required=True, type=Path)
    parser.add_argument("--concurrencies", default=all_levels, help=f"default: {all_levels}")
    parser.add_argument("--server-url", default="http://localhost:8000")
    arguments = parser.parse_args()

    concurrencies = [int(concurrency) for concurrency in arguments.concurrencies.split(",")]
    unknown_levels = set(concurrencies) - set(settings.requests_by_concurrency)
    if unknown_levels:
        raise SystemExit(f"env/bench.env has no request count for concurrency {sorted(unknown_levels)}")
    check_prompts(settings.prompts_sha256)
    results_folder = arguments.results_folder.resolve()
    if list(results_folder.glob("chat-*")):
        raise SystemExit(f"{results_folder} already has chat results, and results are never overwritten.")
    results_folder.mkdir(parents=True, exist_ok=True)

    runs_by_concurrency: dict[int, list[dict]] = {concurrency: [] for concurrency in concurrencies}
    with httpx.Client(base_url=arguments.server_url, timeout=30) as client:
        for run_number in range(1, settings.run_count + 1):
            for concurrency in concurrencies:
                result_path = results_folder / f"chat-concurrency-{concurrency}-run-{run_number}.json"
                command = benchmark_command(
                    settings, arguments.server_url, arguments.label, concurrency, result_path
                )
                result, activity = run_benchmark(client, command, result_path)
                problems = find_problems(result, activity, settings, concurrency)
                if problems:
                    raise SystemExit(f"{result_path.name} can't be used: " + "; ".join(problems))
                runs_by_concurrency[concurrency].append(result)
                print(
                    f"run {run_number}, concurrency {concurrency:>3}: "
                    f"{result['output_throughput']:,.0f} tokens/s, "
                    f"median TPOT {result['median_tpot_ms']:.2f} ms, "
                    f"median TTFT {result['median_ttft_ms']:,.0f} ms, {result['duration']:.0f} s",
                    flush=True,
                )

    rows = []
    print(f"\n{arguments.label}, median of {settings.run_count} runs (lowest to highest)")
    for concurrency, runs in runs_by_concurrency.items():
        request_count = settings.requests_by_concurrency[concurrency]
        summary = summarize(runs, request_count)
        rows.append(
            {
                "label": arguments.label,
                "workload": "chat",
                "concurrency": concurrency,
                "requests": request_count,
                "runs": len(runs),
                **summary,
                "results_folder": results_folder.name,
            }
        )
        print(
            f"  concurrency {concurrency:>3}: {summary['output_tokens_per_second']:,.0f} tokens/s "
            f"({summary['output_tokens_per_second_lowest']:,.0f} to "
            f"{summary['output_tokens_per_second_highest']:,.0f}), "
            f"TPOT {summary['tpot_median_ms']:.2f} ms "
            f"({summary['tpot_median_ms_lowest']:.2f} to {summary['tpot_median_ms_highest']:.2f})"
        )
        for message in find_outlying_runs(runs):
            print(f"    FLAG: {message}")
    append_to_summary_file(rows)
    print(f"Saved to {results_folder} and {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
