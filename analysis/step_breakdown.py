"""Where the time in a decode step goes, from the Nsight Systems captures in results/profiles/.

    python3 analysis/step_breakdown.py

Reads every results/profiles/<label>/*.sqlite that has kernels (they stay out of git) and writes:
- results/profiles/step_breakdown.csv: time per decode step for each part of the model
- results/profiles/prefill_steps.csv: one row per step that processed prompt tokens

Two things to know about the numbers:
1. They are elapsed time, not summed kernel time. In each layer, the shared expert and the routed experts
   run at the same time on two GPU streams, so kernel times add up to about 140% of the real step. When n
   kernels run at once, each gets 1/n of that moment, and the parts then add up to the step.
2. A decode step runs from the start of one CUDA graph to the start of the next, so it includes lm_head,
   sampling and any time the GPU sat idle in between.
"""

import bisect
import csv
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple

import yaml

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
PROFILES_DIRECTORY = PROJECT_DIRECTORY / "results" / "profiles"
CATEGORIES_PATH = PROJECT_DIRECTORY / "analysis" / "kernel_categories.yaml"

# Which load each capture recorded. A capture that isn't listed here is an error, not a guess.
WORKLOAD_BY_CAPTURE = {
    "fp4-marlin/capture.1": ("chat", 1),
    "fp4-marlin/capture.2": ("chat", 8),
    "fp4-marlin/capture.3": ("chat", 16),
    "fp4-marlin/agent.1": ("agent", 1),
    "fp4-marlin/agent.2": ("agent", 1),
    "fp4-marlin/agent-8-sessions.1": ("agent", 8),
    "fp4-flashinfer-b12x-no-deepgemm/capture.1": ("chat", 8),
    "fp4-flashinfer-b12x-no-deepgemm/capture.2": ("chat", 16),
    "fp4-b12x/capture.1": ("chat", 1),
}

# vLLM labels each engine step: execute_context_<requests>(<prompt tokens>)_generation_<requests>(<tokens>)
STEP_LABEL = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
LINEAR_LAYER_KERNEL = re.compile(r"cudnn|nvjet|gemvx|splitKreduce|cutlass_80_wmma|sm\d+_\w*gemm")
ROUTED_EXPERT_MATMUL_KERNEL = re.compile(r"marlin_moe|flashinferfused_moe|b12xmoe")
# The graph runs a step's kernels in the same order every time, so a step this much longer than the median
# was waiting for something else, such as the agent's next request.
LONGEST_STEP_IN_MEDIANS = 1.5


class Kernel(NamedTuple):
    start: int  # nanoseconds
    end: int
    launched_at: int  # when the CPU launched it
    launch_id: int  # every kernel in one run of a CUDA graph has the same one
    graph_id: int | None  # None: launched on its own, outside a CUDA graph
    node_id: int | None  # increases in program order within a graph
    name: str


class EngineStep(NamedTuple):
    start: int
    end: int
    prompt_tokens: int
    decoding_requests: int


def read_capture(path: Path) -> tuple[list[Kernel], list[EngineStep]]:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        return [], []
    kernels = [
        Kernel(*row)
        for row in connection.execute(
            """SELECT kernel.start, kernel.end, launch.start, kernel.correlationId, kernel.graphId,
                      kernel.graphNodeId, name.value
               FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel
               JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS launch ON launch.correlationId = kernel.correlationId
               JOIN StringIds AS name ON name.id = kernel.demangledName
               ORDER BY kernel.start"""
        )
    ]
    steps = []
    for start, end, label in connection.execute(
        """SELECT start, end, coalesce(text, (SELECT value FROM StringIds WHERE id = textId))
           FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start"""
    ):
        if match := STEP_LABEL.fullmatch(label or ""):
            steps.append(EngineStep(start, end, int(match[2]), int(match[3])))
    return kernels, steps


def name_parts_in_program_order(kernel_names: list[str]) -> list[str]:
    """The part of the model each kernel of a decode graph belongs to.

    Every layer runs in the same order: a norm, then Gated DeltaNet or attention, a second norm, the shared
    expert (its last kernel multiplies by its gate), then the routed experts and the residual add."""
    parts = []
    block = None
    for index, name in enumerate(kernel_names):
        if "_gemma_add_rms_norm" in name:
            block = "mixer"
            block_names = []
            for later_name in kernel_names[index + 1 :]:
                if "FusedAddRMSNorm" in later_name:
                    break
                block_names.append(later_name)
            is_gated_deltanet = any("gated_delta" in block_name for block_name in block_names)
            mixer = "Gated DeltaNet" if is_gated_deltanet else "attention"
            parts.append("norms and residual adds")
        elif "FusedAddRMSNorm" in name:
            block = "shared expert"
            parts.append("norms and residual adds")
        elif block == "mixer":
            parts.append(f"{mixer}, projections" if LINEAR_LAYER_KERNEL.search(name) else f"{mixer}, the rest")
        elif block == "shared expert":
            parts.append("shared expert")
            if "MulFunctor" in name:
                block = "routed experts"
        elif block == "routed experts":
            if ROUTED_EXPERT_MATMUL_KERNEL.search(name):
                parts.append("routed experts, matmuls")
            elif "CUDAFunctor_add" in name:
                parts.append("norms and residual adds")
            else:
                parts.append("routed experts, routing and bookkeeping")
        else:
            raise ValueError(f"kernel {index} comes before the first norm: {name[:100]}")
    return parts


def split_elapsed_time(intervals: list[tuple[int, int, object]]) -> Counter:
    """Elapsed time per key. While n intervals overlap, each gets 1/n of the time."""
    events = sorted(
        event
        for index, (start, end, _) in enumerate(intervals)
        for event in ((start, 1, index), (end, 0, index))
    )
    elapsed = Counter()
    running = set()
    previous_time = None
    for time, is_start, index in events:
        if running and time > previous_time:
            for running_index in running:
                elapsed[intervals[running_index][2]] += (time - previous_time) / len(running)
        if is_start:
            running.add(index)
        else:
            running.discard(index)
        previous_time = time
    return elapsed


def assign_engine_steps(kernels: list[Kernel], steps: list[EngineStep]) -> list[int | None]:
    """The index of the engine step that launched each kernel. None for work between steps."""
    step_starts = [step.start for step in steps]
    step_indexes = []
    for kernel in kernels:
        index = bisect.bisect_right(step_starts, kernel.launched_at) - 1
        step_indexes.append(index if index >= 0 and kernel.launched_at <= steps[index].end else None)
    return step_indexes


def break_down_decode_steps(kernels, steps, step_indexes) -> tuple[int, float, dict[str, float]]:
    """(decode steps used, median step in ms, microseconds per step for each part)."""
    # Short prefills also use CUDA graphs, one small graph per piece of a layer, so skip those steps here.
    kernels_by_launch = defaultdict(list)
    for kernel, step_index in zip(kernels, step_indexes):
        if kernel.graph_id is not None and step_index is not None and steps[step_index].prompt_tokens == 0:
            kernels_by_launch[kernel.launch_id].append(kernel)
    part_by_node = {}
    for launch in kernels_by_launch.values():
        graph_id = launch[0].graph_id
        if graph_id not in part_by_node:
            in_program_order = sorted(launch, key=lambda kernel: kernel.node_id)
            parts = name_parts_in_program_order([kernel.name for kernel in in_program_order])
            part_by_node[graph_id] = {k.node_id: part for k, part in zip(in_program_order, parts)}

    window_starts = sorted(launch[0].start for launch in kernels_by_launch.values())
    windows_with_prefill = set()
    intervals = []
    for kernel, step_index in zip(kernels, step_indexes):
        window = bisect.bisect_right(window_starts, kernel.start) - 1
        if not 0 <= window < len(window_starts) - 1:
            continue
        if step_index is not None and steps[step_index].prompt_tokens > 0:
            windows_with_prefill.add(window)
            continue
        if kernel.graph_id is not None:
            part = part_by_node[kernel.graph_id][kernel.node_id]
        elif "marlin::Marlin" in kernel.name:
            part = "lm_head"
        else:
            part = "sampling and step setup"
        intervals.append((kernel.start, kernel.end, (window, part)))

    durations = {
        window: window_starts[window + 1] - window_starts[window]
        for window in range(len(window_starts) - 1)
        if window not in windows_with_prefill
    }
    median_duration = statistics.median(durations.values())
    kept = {w: d for w, d in durations.items() if d < LONGEST_STEP_IN_MEDIANS * median_duration}

    nanoseconds_by_part = Counter()
    for (window, part), nanoseconds in split_elapsed_time(intervals).items():
        if window in kept:
            nanoseconds_by_part[part] += nanoseconds
    nanoseconds_by_part["GPU idle"] = sum(kept.values()) - sum(nanoseconds_by_part.values())
    microseconds_per_step = {part: ns / len(kept) / 1e3 for part, ns in nanoseconds_by_part.items()}
    return len(kept), median_duration / 1e6, microseconds_per_step


def measure_prefill_steps(kernels, steps, step_indexes) -> list[tuple[int, int, float, float]]:
    """(prompt tokens, requests decoding alongside, elapsed ms, ms the GPU was busy) per prefill step."""
    kernels_by_step = defaultdict(list)
    for kernel, step_index in zip(kernels, step_indexes):
        if step_index is not None and steps[step_index].prompt_tokens > 0:
            kernels_by_step[step_index].append(kernel)
    rows = []
    for step_index, step_kernels in sorted(kernels_by_step.items()):
        elapsed = max(kernel.end for kernel in step_kernels) - step_kernels[0].start
        busy = split_elapsed_time([(kernel.start, kernel.end, "busy") for kernel in step_kernels])["busy"]
        step = steps[step_index]
        rows.append((step.prompt_tokens, step.decoding_requests, elapsed / 1e6, busy / 1e6))
    return rows


def analyze_capture(path: Path):
    kernels, steps = read_capture(path)
    if not kernels:
        return None
    step_indexes = assign_engine_steps(kernels, steps)
    elapsed_ms = (max(kernel.end for kernel in kernels) - kernels[0].start) / 1e6
    return (
        break_down_decode_steps(kernels, steps, step_indexes),
        measure_prefill_steps(kernels, steps, step_indexes),
        elapsed_ms,
    )


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Saved {path.relative_to(PROJECT_DIRECTORY)}")


def main() -> None:
    categories = yaml.safe_load(CATEGORIES_PATH.read_text())
    category_by_part = {part: category for category, parts in categories.items() for part in parts}
    paths = sorted(PROFILES_DIRECTORY.glob("*/*.sqlite"))
    if not paths:
        raise SystemExit(f"No .sqlite captures under {PROFILES_DIRECTORY}")
    with Pool(4) as pool:
        analyses = pool.map(analyze_capture, paths, chunksize=1)

    breakdown_rows, prefill_rows = [], []
    for path, analysis in zip(paths, analyses):
        capture = f"{path.parent.name}/{path.stem}"
        if analysis is None:
            print(f"{capture}: no kernels, skipped")
            continue
        workload, concurrency = WORKLOAD_BY_CAPTURE[capture]
        (step_count, median_ms, microseconds_by_part), prefill_steps, elapsed_ms = analysis
        mean_step = sum(microseconds_by_part.values())
        for part in category_by_part:
            microseconds = microseconds_by_part.pop(part)
            breakdown_rows.append(
                [capture, workload, concurrency, step_count, f"{median_ms:.3f}", part, category_by_part[part],
                 f"{microseconds:.1f}", f"{microseconds / mean_step:.4f}"]
            )
        if microseconds_by_part:
            raise ValueError(f"{capture}: parts without a category: {sorted(microseconds_by_part)}")
        for prompt_tokens, decoding_requests, step_ms, busy_ms in prefill_steps:
            prefill_rows.append(
                [capture, workload, concurrency, prompt_tokens, decoding_requests, f"{step_ms:.2f}", f"{busy_ms:.2f}"]
            )
        prefill_share = sum(row[2] for row in prefill_steps) / elapsed_ms
        print(f"{capture}: {workload} at {concurrency}, {step_count} decode steps, median {median_ms:.2f} ms, "
              f"{len(prefill_steps)} prefill steps taking {prefill_share:.1%} of the capture")
    write_csv(
        PROFILES_DIRECTORY / "step_breakdown.csv",
        ["capture", "workload", "concurrency", "decode_steps", "median_step_ms", "part", "category",
         "microseconds_per_step", "share_of_step"],
        breakdown_rows,
    )
    write_csv(
        PROFILES_DIRECTORY / "prefill_steps.csv",
        ["capture", "workload", "concurrency", "prompt_tokens", "decoding_requests", "elapsed_ms", "gpu_busy_ms"],
        prefill_rows,
    )


if __name__ == "__main__":
    main()
