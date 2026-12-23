"""Replay the recorded coding-agent sessions against the running server, and time every agent step.

Start one server first, then give the results a label and a new folder:
    python3 scripts/replay.py --label fp4-marlin --results-folder results/raw/<date>-fp4-marlin-agent

The trace (trace/requests.jsonl.gz) holds 30 mini-SWE-agent sessions: 1,426 model calls in all. Each
session is replayed turn by turn, in order:

1. Send the turn's request as the agent recorded it. Its history holds the recorded replies, not the ones
   the model writes now. The new reply is forced to the recorded length and thrown away, so every run
   does exactly the same work.
2. When the reply's last token arrives, wait for the recorded gap, which is the agent running its bash
   command. Then send the next turn. Model time is measured fresh; tool time is the recording's.

At 8 or 16 concurrent sessions, that many sessions run at once, and the next one starts when one ends.
At the end of a run, fewer sessions are left than there are slots, and their steps get faster because they
share the GPU with fewer others. Two things keep that part short. The sessions that took longest in the
recording start first. And at 16 sessions, the trace is queued twice, one copy after the other, because 30
sessions are too few to keep 16 slots full. Each run saves how many sessions were active on average.

What the numbers mean:
- time per agent step: from sending a request to the reply's last token. The tool gap is left out: it
  is a fixed sleep, the same for every server, so adding it would only hide differences.
- time to first token on resume: every turn after a session's first comes right after a tool gap. Most
  of its prompt was already sent last turn, so this is mostly prefill of the new part, plus queueing.
- prefix-cache hit rate: the share of prompt tokens the server took from its cache, from its /metrics.
  The cache keeps only full blocks of 1,088 tokens for this model. If it keeps every full block, 92.8% of
  the trace's prompt tokens can come from it, which is what to expect at one session.
- TPOT (time per output token): as in the chat benchmark, but at agent-sized contexts.

Each copy of the trace, in each run, gets a new cache salt, a string the server mixes into its cache keys.
A session can then only reuse prompts from its own copy, never the same prompts from another copy or from
the run before.

Settings come from env/replay.env. As in the chat benchmark, the harness goes through all the levels once,
then again, three times in all. Each level gets one row in results/summary.csv: the median of the three
runs, the lowest and the highest.

Check the calculations with:
    python3 scripts/test_replay.py
"""

import argparse
import gzip
import hashlib
import json
import shlex
import statistics
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from bench_chat import read_server_metric
from summary_file import SUMMARY_PATH, append_to_summary_file

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_DIRECTORY / "env" / "replay.env"
TRACE_PATH = PROJECT_DIRECTORY / "trace" / "requests.jsonl.gz"

# A whole reply can take minutes (the longest recorded one is 10,287 tokens), but this limit is on the
# wait for each next piece of it.
SECONDS_TO_WAIT_FOR_THE_SERVER = 600
# The project's rule: flag a run this far from the median, but never drop it.
FLAGGED_DISTANCE_FROM_MEDIAN = 0.05
FLAGGED_METRICS = ("step_time_median_ms", "resume_ttft_median_ms")


@dataclass
class ReplaySettings:
    trace_copies_by_concurrency: dict[int, int]
    run_count: int
    warmup_requests: int
    trace_sha256: str


@dataclass
class RecordedCall:
    """One model call as the proxy saw it, with resent copies of the same request merged."""

    messages: list[dict]
    first_sent_unix_time: float
    reply_finished_unix_time: float
    prompt_tokens: int
    completion_tokens: int


@dataclass
class Turn:
    messages: list[dict]
    recorded_prompt_tokens: int
    recorded_completion_tokens: int
    # The agent's time between the previous reply and this request: running its bash command, plus its
    # own bookkeeping. 0 for a session's first turn.
    gap_before_seconds: float


@dataclass
class Session:
    name: str  # session-00 to session-29, in the order they started in the recording
    turns: list[Turn]
    recorded_seconds: float  # from its first request to its last reply, in the recording


@dataclass
class TimedCall:
    """One replayed model call. Times are in seconds since the run started."""

    session_name: str
    turn_index: int
    sent: float
    first_token: float
    last_token: float
    prompt_tokens: int  # as the server counted them
    completion_tokens: int
    recorded_prompt_tokens: int
    recorded_completion_tokens: int


@dataclass
class SessionResult:
    name: str
    trace_copy: int  # 1 for the first copy of the trace in this run, 2 for the second
    started: float  # seconds since the run started
    finished: float
    calls: list[TimedCall]


@dataclass
class ServerActivity:
    """What the server itself reported during one run."""

    most_requests_running: int
    prompt_tokens_queried: int
    prompt_tokens_from_cache: int
    preemptions: int


def read_replay_settings() -> ReplaySettings:
    lines = shlex.split(SETTINGS_PATH.read_text(), comments=True)
    values = dict(line.split("=", 1) for line in lines)
    return ReplaySettings(
        trace_copies_by_concurrency={
            int(concurrency): int(copy_count)
            for concurrency, copy_count in (
                pair.split(":") for pair in values["REPLAY_TRACE_COPIES_BY_CONCURRENCY"].split()
            )
        },
        run_count=int(values["REPLAY_RUN_COUNT"]),
        warmup_requests=int(values["REPLAY_WARMUP_REQUESTS"]),
        trace_sha256=values["TRACE_SHA256"],
    )


def check_trace(expected_sha256: str, trace_path: Path = TRACE_PATH) -> None:
    if not trace_path.exists():
        raise SystemExit(f"{trace_path} is missing.")
    actual_sha256 = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise SystemExit(
            f"The trace's sha256 is {actual_sha256}, but env/replay.env says '{expected_sha256}'"
        )


# Reading the trace


def read_recorded_calls(trace_path: Path) -> list[RecordedCall]:
    """One entry per model call the agent made.

    Four requests were sent twice with an identical body (trace/README.md): three after the agent's 60 s
    client timeout, one after a rate limit. The proxy writes a record when its reply finishes, not when the
    request arrives. So the file's order is not the order requests were sent: a resend that got a quick
    reply is written before the original it replaced. The copies are put back in the order they were sent.
    """
    copies_by_request_body = defaultdict(list)
    with gzip.open(trace_path, "rt") as trace_file:
        for line in trace_file:
            record = json.loads(line)
            copies_by_request_body[record["request_body"]].append(record)

    recorded_calls = []
    for request_body, copies in copies_by_request_body.items():
        copies.sort(key=lambda record: record["request_received_unix_time"])
        # The agent gave up on the earlier copies and used the reply to the last one.
        used_copy = copies[-1]
        if used_copy["response_status_code"] != 200:
            raise ValueError(f"A request's last copy got {used_copy['response_status_code']}, not 200")
        usage = json.loads(used_copy["response_body"])["usage"]
        recorded_calls.append(
            RecordedCall(
                messages=json.loads(request_body)["messages"],
                # The agent asked for this reply when it sent the first copy. Waiting on a copy that timed
                # out, or backing off after a rate limit, was model time in the recording, not tool time.
                first_sent_unix_time=copies[0]["request_received_unix_time"],
                reply_finished_unix_time=used_copy["response_finished_unix_time"],
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
            )
        )
    return recorded_calls


def load_trace_sessions(trace_path: Path = TRACE_PATH) -> list[Session]:
    """The recorded sessions, in the order they started, each with its turns in order."""
    calls_by_task = defaultdict(list)
    for call in read_recorded_calls(trace_path):
        # A session is identified by its first user message, which holds the task statement.
        task = next(message["content"] for message in call.messages if message["role"] == "user")
        calls_by_task[task].append(call)

    sessions_in_start_order = sorted(
        calls_by_task.values(), key=lambda calls: min(call.first_sent_unix_time for call in calls)
    )
    sessions = []
    for session_index, calls in enumerate(sessions_in_start_order):
        name = f"session-{session_index:02d}"
        # Each request repeats the whole conversation so far, so a later turn has more messages.
        calls.sort(key=lambda call: len(call.messages))
        turns = []
        for turn_index, call in enumerate(calls):
            gap_before_seconds = 0.0
            if turn_index > 0:
                previous = calls[turn_index - 1]
                if call.messages[: len(previous.messages)] != previous.messages:
                    raise ValueError(f"{name} turn {turn_index} doesn't continue turn {turn_index - 1}")
                gap_before_seconds = call.first_sent_unix_time - previous.reply_finished_unix_time
                if gap_before_seconds < 0:
                    raise ValueError(f"{name} turn {turn_index} was sent before the previous reply finished")
            turns.append(
                Turn(
                    messages=call.messages,
                    recorded_prompt_tokens=call.prompt_tokens,
                    recorded_completion_tokens=call.completion_tokens,
                    gap_before_seconds=gap_before_seconds,
                )
            )
        sessions.append(
            Session(
                name=name,
                turns=turns,
                recorded_seconds=calls[-1].reply_finished_unix_time - calls[0].first_sent_unix_time,
            )
        )
    return sessions


def longest_first(sessions: list[Session]) -> list[Session]:
    return sorted(sessions, key=lambda session: session.recorded_seconds, reverse=True)


# Sending one turn


def new_cache_salt() -> str:
    return f"replay-{uuid.uuid4().hex}"


def build_request_body(turn: Turn, model_name: str, cache_salt: str) -> dict:
    return {
        "model": model_name,
        # Exactly the messages the agent sent. OpenRouter's own fields (provider, usage, drop_params)
        # are left out. The agent sent no sampling settings, so the server's defaults apply, as
        # DeepInfra's did when it was recorded.
        "messages": turn.messages,
        # Write exactly as many tokens as the recorded reply, even if the model wants to stop sooner.
        "max_tokens": turn.recorded_completion_tokens,
        "ignore_eos": True,
        # Streaming is the only way to see when the first token arrives. The last chunk then carries the
        # server's token counts.
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_salt": cache_salt,
    }


def has_generated_text(chunk: dict) -> bool:
    """vLLM's first chunk carries only the role, and the last one only the token counts."""
    if not chunk["choices"]:
        return False
    delta = chunk["choices"][0]["delta"]
    # Without a reasoning parser, the thinking arrives as ordinary content; with one, as reasoning.
    return any(delta.get(field) for field in ("content", "reasoning", "reasoning_content"))


def send_turn(client: httpx.Client, request_body: dict) -> tuple[float, float, float, dict]:
    """Send one request and time the reply. Returns when it was sent, when its first and last tokens
    arrived (time.perf_counter values), and the server's token counts."""
    sent = time.perf_counter()
    first_token = last_token = usage = None
    with client.stream("POST", "/v1/chat/completions", json=request_body) as response:
        if response.status_code != 200:
            raise RuntimeError(f"Server answered {response.status_code}: {response.read().decode()[:1000]}")
        for line in response.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line.removeprefix("data: "))
            if "error" in chunk:
                raise RuntimeError(f"The server failed partway through a reply: {chunk['error']}")
            if has_generated_text(chunk):
                last_token = time.perf_counter()
                if first_token is None:
                    first_token = last_token
            if chunk.get("usage"):
                usage = chunk["usage"]
    if first_token is None or usage is None:
        raise RuntimeError("The reply had no text, or no token counts")
    return sent, first_token, last_token, usage


# Replaying sessions


def check_token_counts(call: TimedCall) -> None:
    """Stop at the first call that did different work from the recording. A run at one session takes most
    of an hour, so finding out at the end would waste it."""
    for name, server_count, recorded_count in (
        ("prompt", call.prompt_tokens, call.recorded_prompt_tokens),
        ("reply", call.completion_tokens, call.recorded_completion_tokens),
    ):
        if server_count != recorded_count:
            raise RuntimeError(
                f"{call.session_name} turn {call.turn_index}: the {name} was {server_count:,} tokens on this "
                f"server, but {recorded_count:,} in the recording"
            )


def replay_session(
    server_url: str,
    session: Session,
    trace_copy: int,
    model_name: str,
    cache_salt: str,
    run_start: float,
    stop_all_sessions: threading.Event,
) -> SessionResult:
    started = time.perf_counter() - run_start
    calls = []
    # Its own connection, so no two threads ever share one. (64 threads sharing a client hung.)
    with httpx.Client(base_url=server_url, timeout=SECONDS_TO_WAIT_FOR_THE_SERVER) as client:
        for turn_index, turn in enumerate(session.turns):
            # The recorded tool gap. Waiting on the stop signal instead of sleeping means a failure in
            # another session ends this one too, right away.
            if stop_all_sessions.wait(turn.gap_before_seconds):
                raise RuntimeError(f"{session.name} stopped, because another session failed")
            sent, first_token, last_token, usage = send_turn(
                client, build_request_body(turn, model_name, cache_salt)
            )
            call = TimedCall(
                session_name=session.name,
                turn_index=turn_index,
                sent=sent - run_start,
                first_token=first_token - run_start,
                last_token=last_token - run_start,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                recorded_prompt_tokens=turn.recorded_prompt_tokens,
                recorded_completion_tokens=turn.recorded_completion_tokens,
            )
            check_token_counts(call)
            calls.append(call)
    finished = time.perf_counter() - run_start
    print(
        f"    {session.name} (copy {trace_copy}) done: {len(calls)} steps, {finished:,.0f} s into the run",
        flush=True,
    )
    return SessionResult(
        name=session.name, trace_copy=trace_copy, started=started, finished=finished, calls=calls
    )


def replay_all_sessions(
    metrics_client: httpx.Client,
    server_url: str,
    sessions: list[Session],
    model_name: str,
    concurrency: int,
    cache_salts: list[str],
) -> tuple[list[SessionResult], int, float]:
    """Replay every session once per cache salt, at most `concurrency` at once. Returns each session's
    result in the order they were queued, the most requests the server ran at once, and how many seconds
    the run took."""
    stop_all_sessions = threading.Event()
    most_requests_running = 0
    run_start = time.perf_counter()
    # The pool starts sessions in the order they were submitted, a new one each time a slot frees up.
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(
                replay_session,
                server_url,
                session,
                trace_copy,
                model_name,
                cache_salt,
                run_start,
                stop_all_sessions,
            )
            # All of copy 1 is queued before copy 2, so the run starts with 16 different sessions.
            for trace_copy, cache_salt in enumerate(cache_salts, start=1)
            for session in sessions
        ]
        try:
            # While the sessions run, ask the server once a second how many requests it is working on.
            unfinished = futures
            while unfinished:
                finished, unfinished = wait(unfinished, timeout=1, return_when=FIRST_EXCEPTION)
                requests_running = read_server_metric(metrics_client, "vllm:num_requests_running")
                most_requests_running = max(most_requests_running, requests_running)
                for future in finished:
                    future.result()  # Raises the session's error, if it had one.
        except BaseException:
            stop_all_sessions.set()
            raise
    run_seconds = time.perf_counter() - run_start
    return [future.result() for future in futures], most_requests_running, run_seconds


def warm_up(
    server_url: str, sessions: list[Session], model_name: str, warmup_requests: int, concurrency: int
) -> None:
    """Send a few first turns, untimed, so the GPU is at full clock speed when the run starts. They get their
    own cache salt, so the run can't reuse them."""
    warmup_salt = new_cache_salt()

    def send_first_turn(session: Session) -> None:
        with httpx.Client(base_url=server_url, timeout=SECONDS_TO_WAIT_FOR_THE_SERVER) as client:
            send_turn(client, build_request_body(session.turns[0], model_name, warmup_salt))

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(send_first_turn, sessions[:warmup_requests]))


def read_cache_and_preemption_counters(metrics_client: httpx.Client) -> dict[str, int]:
    return {
        name: read_server_metric(metrics_client, name)
        for name in (
            "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_hits_total",
            "vllm:num_preemptions_total",
        )
    }


# Checking and summarizing


def find_problems(activity: ServerActivity, concurrency: int) -> list[str]:
    """Ways a run can finish without an error and still measure the wrong thing. Token counts are checked
    earlier, as each reply arrives (check_token_counts)."""
    problems = []
    if activity.preemptions != 0:
        problems.append(f"the KV cache filled up and {activity.preemptions} requests were paused")
    if activity.most_requests_running > concurrency:
        problems.append(
            f"the server ran {activity.most_requests_running} requests at once, more than {concurrency} "
            "sessions can send, so something else is using it"
        )
    return problems


def percentile_99(values: list[float]) -> float:
    # The same interpolation as numpy's default, which vllm bench serve uses for the chat numbers.
    return statistics.quantiles(values, n=100, method="inclusive")[98]


def measure_run(session_results: list[SessionResult], activity: ServerActivity) -> dict[str, float]:
    """One number per metric for one run. Medians and p99s are taken over every model call."""
    calls = [call for session in session_results for call in session.calls]
    step_times_ms = [(call.last_token - call.sent) * 1000 for call in calls]
    resume_ttfts_ms = [(call.first_token - call.sent) * 1000 for call in calls if call.turn_index > 0]
    tpots_ms = [
        (call.last_token - call.first_token) * 1000 / (call.completion_tokens - 1)
        for call in calls
        if call.completion_tokens > 1
    ]
    return {
        "step_time_median_ms": statistics.median(step_times_ms),
        "step_time_p99_ms": percentile_99(step_times_ms),
        "resume_ttft_median_ms": statistics.median(resume_ttfts_ms),
        "resume_ttft_p99_ms": percentile_99(resume_ttfts_ms),
        "tpot_median_ms": statistics.median(tpots_ms),
        "tpot_p99_ms": percentile_99(tpots_ms),
        "prefix_cache_hit_rate": activity.prompt_tokens_from_cache / activity.prompt_tokens_queried,
    }


def average_sessions_active(session_results: list[SessionResult], run_seconds: float) -> float:
    """Below the concurrency when the run ends with fewer sessions left than slots."""
    return sum(session.finished - session.started for session in session_results) / run_seconds


def summarize(runs: list[dict[str, float]]) -> dict[str, float]:
    """The median, lowest and highest of each metric over the repeats of one level."""
    summary = {}
    for metric_name in runs[0]:
        values = [run[metric_name] for run in runs]
        summary[metric_name] = statistics.median(values)
        summary[f"{metric_name}_lowest"] = min(values)
        summary[f"{metric_name}_highest"] = max(values)
    return summary


def median_and_spread(summary: dict[str, float], metric_name: str, number_format: str) -> str:
    median, lowest, highest = (
        summary[f"{metric_name}{suffix}"] for suffix in ("", "_lowest", "_highest")
    )
    return f"{median:{number_format}} ({lowest:{number_format}} to {highest:{number_format}})"


def find_outlying_runs(runs: list[dict[str, float]]) -> list[str]:
    messages = []
    for metric_name in FLAGGED_METRICS:
        values = [run[metric_name] for run in runs]
        median = statistics.median(values)
        for run_number, value in enumerate(values, start=1):
            distance = value / median - 1
            if abs(distance) > FLAGGED_DISTANCE_FROM_MEDIAN:
                messages.append(f"run {run_number} {metric_name} is {distance:+.1%} from the median")
    return messages


# One run of one level, and the whole benchmark


def run_once(
    metrics_client: httpx.Client,
    server_url: str,
    sessions: list[Session],
    model_name: str,
    settings: ReplaySettings,
    concurrency: int,
) -> tuple[dict, list[SessionResult], ServerActivity]:
    warm_up(server_url, sessions, model_name, settings.warmup_requests, concurrency)
    trace_copies = settings.trace_copies_by_concurrency[concurrency]
    cache_salts = [new_cache_salt() for _ in range(trace_copies)]
    counters_before = read_cache_and_preemption_counters(metrics_client)
    started_unix_time = time.time()
    session_results, most_requests_running, run_seconds = replay_all_sessions(
        metrics_client, server_url, sessions, model_name, concurrency, cache_salts
    )
    counters_after = read_cache_and_preemption_counters(metrics_client)
    counted = {name: counters_after[name] - counters_before[name] for name in counters_after}
    activity = ServerActivity(
        most_requests_running=most_requests_running,
        prompt_tokens_queried=counted["vllm:prefix_cache_queries_total"],
        prompt_tokens_from_cache=counted["vllm:prefix_cache_hits_total"],
        preemptions=counted["vllm:num_preemptions_total"],
    )
    run_record = {
        "concurrency": concurrency,
        "started_unix_time": started_unix_time,
        "seconds": run_seconds,
        "cache_salts": cache_salts,  # one per copy of the trace
        "average_sessions_active": average_sessions_active(session_results, run_seconds),
        "server_activity": asdict(activity),
        "sessions": [asdict(session) for session in session_results],
    }
    return run_record, session_results, activity


def main() -> None:
    settings = read_replay_settings()
    all_levels = ",".join(str(level) for level in settings.trace_copies_by_concurrency)

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--label", required=True, help="a name for this server, such as fp4-marlin")
    parser.add_argument("--results-folder", required=True, type=Path)
    parser.add_argument("--concurrencies", default=all_levels, help=f"default: {all_levels}")
    parser.add_argument("--server-url", default="http://localhost:8000")
    arguments = parser.parse_args()

    concurrencies = [int(level) for level in arguments.concurrencies.split(",")]
    unknown_levels = set(concurrencies) - set(settings.trace_copies_by_concurrency)
    if unknown_levels:
        raise SystemExit(f"env/replay.env doesn't list concurrency {sorted(unknown_levels)}")
    check_trace(settings.trace_sha256)
    results_folder = arguments.results_folder.resolve()
    if list(results_folder.glob("agent-*")):
        raise SystemExit(f"{results_folder} already has agent results, and results are never overwritten.")
    results_folder.mkdir(parents=True, exist_ok=True)

    sessions = longest_first(load_trace_sessions())
    call_count = sum(len(session.turns) for session in sessions)
    print(f"{len(sessions)} sessions, {call_count:,} model calls", flush=True)

    runs_by_concurrency: dict[int, list[dict[str, float]]] = {level: [] for level in concurrencies}
    with httpx.Client(base_url=arguments.server_url, timeout=30) as metrics_client:
        model_name = metrics_client.get("/v1/models").raise_for_status().json()["data"][0]["id"]
        vllm_version = metrics_client.get("/version").raise_for_status().json()["version"]
        for run_number in range(1, settings.run_count + 1):
            for concurrency in concurrencies:
                trace_copies = settings.trace_copies_by_concurrency[concurrency]
                print(
                    f"run {run_number}, {concurrency} sessions at once, trace queued {trace_copies}x:",
                    flush=True,
                )
                run_record, session_results, activity = run_once(
                    metrics_client, arguments.server_url, sessions, model_name, settings, concurrency
                )
                metrics = measure_run(session_results, activity)
                result_path = results_folder / f"agent-sessions-{concurrency}-run-{run_number}.json"
                # Saved before the checks, so a run that fails them can still be looked at.
                result = {
                    "label": arguments.label,
                    "run_number": run_number,
                    "model": model_name,
                    "vllm_version": vllm_version,
                    "trace_sha256": settings.trace_sha256,
                    "metrics": metrics,
                    **run_record,
                }
                result_path.write_text(json.dumps(result) + "\n")
                problems = find_problems(activity, concurrency)
                if problems:
                    raise SystemExit(f"{result_path.name} can't be used: " + "; ".join(problems))
                runs_by_concurrency[concurrency].append(metrics)
                print(
                    f"  step {metrics['step_time_median_ms']:,.0f} ms "
                    f"(p99 {metrics['step_time_p99_ms']:,.0f}), "
                    f"resume TTFT {metrics['resume_ttft_median_ms']:,.0f} ms, "
                    f"TPOT {metrics['tpot_median_ms']:.2f} ms, "
                    f"cache hits {metrics['prefix_cache_hit_rate']:.1%}, "
                    f"{run_record['average_sessions_active']:.1f} sessions active on average, "
                    f"{run_record['seconds']:,.0f} s",
                    flush=True,
                )

    rows = []
    print(f"\n{arguments.label}, median of {settings.run_count} runs (lowest to highest)")
    for concurrency, runs in runs_by_concurrency.items():
        summary = summarize(runs)
        rows.append(
            {
                "label": arguments.label,
                "workload": "agent",
                "concurrency": concurrency,
                "requests": call_count * settings.trace_copies_by_concurrency[concurrency],
                "runs": len(runs),
                **summary,
                "results_folder": results_folder.name,
            }
        )
        print(
            f"  {concurrency:>2} sessions: "
            f"step {median_and_spread(summary, 'step_time_median_ms', ',.0f')} ms, "
            f"resume TTFT {median_and_spread(summary, 'resume_ttft_median_ms', ',.0f')} ms, "
            f"cache hits {median_and_spread(summary, 'prefix_cache_hit_rate', '.1%')}"
        )
        for message in find_outlying_runs(runs):
            print(f"    FLAG: {message}")
    append_to_summary_file(rows)
    print(f"Saved to {results_folder} and {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
