"""Checks for scripts/replay.py and scripts/summary_file.py. Plain Python, no pytest needed:
python3 scripts/test_replay.py
"""

import csv
import gzip
import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from replay import (
    TRACE_PATH,
    ServerActivity,
    Session,
    SessionResult,
    TimedCall,
    Turn,
    build_request_body,
    check_token_counts,
    find_outlying_runs,
    find_problems,
    has_generated_text,
    load_trace_sessions,
    longest_first,
    measure_run,
    read_replay_settings,
    replay_all_sessions,
    summarize,
)
from summary_file import SUMMARY_COLUMNS, SUMMARY_PATH, append_to_summary_file

# The recorded trace isn't in every copy of this repo. Without it, these tests are skipped.
TESTS_THAT_NEED_THE_TRACE = {
    "test_settings_file_can_be_read",
    "test_trace_holds_30_sessions_and_1426_model_calls",
    "test_recorded_gaps_are_tool_time_only",
    "test_request_is_the_recorded_messages_with_a_forced_length",
}
# Reading the 20 MB trace takes a few seconds, so it is read once for every test.
RECORDED_SESSIONS = load_trace_sessions() if TRACE_PATH.exists() else []
GOOD_ACTIVITY = ServerActivity(
    most_requests_running=8, prompt_tokens_queried=1000, prompt_tokens_from_cache=900, preemptions=0
)


def make_call(turn_index=1, sent=0.0, first_token=0.1, last_token=1.1, completion_tokens=101, **changes):
    call = TimedCall(
        session_name="session-00",
        turn_index=turn_index,
        sent=sent,
        first_token=first_token,
        last_token=last_token,
        prompt_tokens=5000,
        completion_tokens=completion_tokens,
        recorded_prompt_tokens=5000,
        recorded_completion_tokens=completion_tokens,
    )
    for name, value in changes.items():
        setattr(call, name, value)
    return call


def as_one_session(calls: list[TimedCall]) -> list[SessionResult]:
    return [SessionResult(name="session-00", trace_copy=1, started=0.0, finished=10.0, calls=calls)]


def write_made_up_trace(folder: Path, records: list[dict]) -> Path:
    trace_path = folder / "requests.jsonl.gz"
    trace_path.write_bytes(gzip.compress("".join(json.dumps(record) + "\n" for record in records).encode()))
    return trace_path


def made_up_record(messages, sent, finished, status=200, completion_tokens=10) -> dict:
    return {
        "request_received_unix_time": sent,
        "response_finished_unix_time": finished,
        "response_status_code": status,
        "request_body": json.dumps({"model": "m", "messages": messages}),
        "response_body": json.dumps(
            {"usage": {"prompt_tokens": 100, "completion_tokens": completion_tokens}}
        ),
    }


def test_settings_file_can_be_read():
    settings = read_replay_settings()
    assert settings.trace_copies_by_concurrency == {1: 1, 8: 1, 16: 2}
    assert settings.run_count == 3
    # The same fingerprint as the trace's own checksum file, and the file on disk.
    checksums = (TRACE_PATH.parent / "SHA256SUMS").read_text()
    assert f"{settings.trace_sha256}  requests.jsonl.gz" in checksums
    assert hashlib.sha256(TRACE_PATH.read_bytes()).hexdigest() == settings.trace_sha256


def test_trace_holds_30_sessions_and_1426_model_calls():
    assert len(RECORDED_SESSIONS) == 30
    turns = [turn for session in RECORDED_SESSIONS for turn in session.turns]
    assert len(turns) == 1426  # 1,430 records, minus 4 resent copies
    assert sum(turn.recorded_prompt_tokens for turn in turns) == 19_560_285
    assert sum(turn.recorded_completion_tokens for turn in turns) == 392_059
    assert sorted(len(session.turns) for session in RECORDED_SESSIONS)[::29] == [21, 107]


def test_recorded_gaps_are_tool_time_only():
    gaps = [turn.gap_before_seconds for session in RECORDED_SESSIONS for turn in session.turns[1:]]
    assert min(gaps) >= 0
    # The infinite loop in django__django-15781, killed at the sandbox's 60 s command timeout.
    assert 60 < max(gaps) < 61
    # Not the 64 s the agent spent waiting on a request that timed out.
    assert sum(gap > 61 for gap in gaps) == 0
    assert 850 < sum(gaps) < 865
    assert all(session.turns[0].gap_before_seconds == 0 for session in RECORDED_SESSIONS)


def test_a_resend_written_before_its_original_is_still_the_copy_used():
    system = {"role": "system", "content": "be brief"}
    task = {"role": "user", "content": "fix the bug"}
    first_turn = [system, task]
    second_turn = first_turn + [{"role": "assistant", "content": "ls"}, {"role": "user", "content": "a.py"}]
    records = [
        made_up_record(first_turn, sent=100.0, finished=102.0),
        # The second turn's resend, sent at 170, got a quick reply, so the proxy wrote it first.
        made_up_record(second_turn, sent=170.0, finished=171.0, completion_tokens=20),
        # The original, sent at 105, 3 s after the first reply. Its reply took 120 s, and the agent
        # had stopped waiting at 165.
        made_up_record(second_turn, sent=105.0, finished=225.0, completion_tokens=999),
    ]
    with tempfile.TemporaryDirectory() as folder:
        [session] = load_trace_sessions(write_made_up_trace(Path(folder), records))
    assert [turn.recorded_completion_tokens for turn in session.turns] == [10, 20]
    assert session.turns[1].gap_before_seconds == 3.0  # from the first reply to the original's send
    assert session.recorded_seconds == 71.0  # from 100 to the resend's reply at 171


def test_sessions_are_kept_apart_by_their_task():
    records = [
        made_up_record([{"role": "user", "content": "task A"}], sent=1.0, finished=2.0),
        made_up_record([{"role": "user", "content": "task B"}], sent=1.5, finished=9.0),
    ]
    with tempfile.TemporaryDirectory() as folder:
        sessions = load_trace_sessions(write_made_up_trace(Path(folder), records))
    assert [session.name for session in sessions] == ["session-00", "session-01"]
    assert [session.name for session in longest_first(sessions)] == ["session-01", "session-00"]


def test_request_is_the_recorded_messages_with_a_forced_length():
    turn = RECORDED_SESSIONS[0].turns[3]
    body = build_request_body(turn, "nvidia/Qwen3.6-35B-A3B-NVFP4", "replay-abc")
    assert body["messages"] is turn.messages
    assert body["model"] == "nvidia/Qwen3.6-35B-A3B-NVFP4"
    assert body["max_tokens"] == turn.recorded_completion_tokens and body["ignore_eos"] is True
    assert body["cache_salt"] == "replay-abc"
    # No sampling settings, as the agent sent none, and none of OpenRouter's own fields.
    assert not {"temperature", "top_p", "top_k", "seed", "provider", "usage"} & body.keys()


def test_each_copy_of_the_trace_gets_its_own_salt_and_waits_its_turn():
    def one_turn_session(name):
        turn = Turn(
            messages=[{"role": "user", "content": name}],
            recorded_prompt_tokens=100,
            recorded_completion_tokens=10,
            gap_before_seconds=0.0,
        )
        return Session(name=name, turns=[turn], recorded_seconds=1.0)

    requests_sent = []

    def pretend_to_send(client, request_body):
        requests_sent.append((request_body["messages"][0]["content"], request_body["cache_salt"]))
        return 0.0, 0.1, 0.2, {"prompt_tokens": 100, "completion_tokens": 10}

    sessions = [one_turn_session("long"), one_turn_session("short")]
    with (
        patch("replay.send_turn", pretend_to_send),
        patch("replay.read_server_metric", lambda client, name: 0),
    ):
        results, _, _ = replay_all_sessions(
            None, "http://unused", sessions, "m", concurrency=1, cache_salts=["salt-1", "salt-2"]
        )
    assert requests_sent == [
        ("long", "salt-1"),
        ("short", "salt-1"),
        ("long", "salt-2"),
        ("short", "salt-2"),
    ]
    assert [(result.name, result.trace_copy) for result in results] == [
        ("long", 1),
        ("short", 1),
        ("long", 2),
        ("short", 2),
    ]


def test_first_token_is_the_first_chunk_with_text():
    role_only = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}
    counts_only = {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3}}
    content = {"choices": [{"index": 0, "delta": {"content": "THOUGHT"}}]}
    reasoning = {"choices": [{"index": 0, "delta": {"reasoning": "Let me"}}]}
    assert [has_generated_text(chunk) for chunk in (role_only, counts_only, content, reasoning)] == [
        False,
        False,
        True,
        True,
    ]


def test_good_run_has_no_problems():
    check_token_counts(make_call())
    assert find_problems(GOOD_ACTIVITY, concurrency=8) == []


def test_each_kind_of_bad_run_is_caught():
    bad_calls = [
        make_call(prompt_tokens=4999),
        make_call(completion_tokens=100, recorded_completion_tokens=101),
    ]
    for bad_call in bad_calls:
        try:
            check_token_counts(bad_call)
        except RuntimeError:
            continue
        raise AssertionError("a call with the wrong token count was accepted")
    bad_activities = [
        ServerActivity(
            most_requests_running=9, prompt_tokens_queried=1, prompt_tokens_from_cache=0, preemptions=0
        ),
        ServerActivity(
            most_requests_running=8, prompt_tokens_queried=1, prompt_tokens_from_cache=0, preemptions=2
        ),
    ]
    for bad_activity in bad_activities:
        assert len(find_problems(bad_activity, concurrency=8)) == 1


def test_run_metrics_by_hand():
    calls = [
        # A session's first turn: its TTFT is a cold start, not a resume, so it is left out of resume TTFT.
        make_call(turn_index=0, sent=0.0, first_token=2.0, last_token=3.0, completion_tokens=101),
        make_call(turn_index=1, sent=10.0, first_token=10.1, last_token=10.6, completion_tokens=101),
        make_call(turn_index=2, sent=20.0, first_token=20.3, last_token=22.3, completion_tokens=401),
    ]
    metrics = measure_run(as_one_session(calls), GOOD_ACTIVITY)
    assert round(metrics["step_time_median_ms"]) == 2300  # steps of 3,000, 600 and 2,300 ms
    assert round(metrics["resume_ttft_median_ms"]) == 200  # 100 and 300 ms
    assert round(metrics["tpot_median_ms"], 6) == 5.0  # 10, 5 and 5 ms per token after the first
    assert metrics["prefix_cache_hit_rate"] == 0.9


def test_summary_is_the_median_not_the_mean():
    runs = [{"step_time_median_ms": value} for value in (100, 300, 110)]
    assert summarize(runs) == {
        "step_time_median_ms": 110,
        "step_time_median_ms_lowest": 100,
        "step_time_median_ms_highest": 300,
    }


def test_only_runs_more_than_5_percent_off_are_flagged():
    def run(step_ms):
        return {"step_time_median_ms": step_ms, "resume_ttft_median_ms": 100}

    assert find_outlying_runs([run(100), run(104), run(96)]) == []
    assert find_outlying_runs([run(100), run(100), run(94)]) == [
        "run 3 step_time_median_ms is -6.0% from the median"
    ]


def test_agent_rows_fit_the_summary_columns():
    metrics = measure_run(as_one_session([make_call(), make_call(turn_index=2)]), GOOD_ACTIVITY)
    assert set(summarize([metrics])) <= set(SUMMARY_COLUMNS)


def test_summary_file_refuses_a_different_header():
    row = {"label": "fp4-marlin", "workload": "agent", "concurrency": 1, "step_time_median_ms": 900}
    with tempfile.TemporaryDirectory() as folder:
        summary_path = Path(folder) / "summary.csv"
        append_to_summary_file([row], summary_path)
        append_to_summary_file([row], summary_path)
        rows = list(csv.DictReader(summary_path.open(newline="")))
        assert len(rows) == 2 and rows[0]["step_time_median_ms"] == "900" and rows[0]["ttft_median_ms"] == ""

        summary_path.write_text("label,workload\n")
        try:
            append_to_summary_file([row], summary_path)
        except SystemExit:
            return
    raise AssertionError("a file with other columns was appended to")


def test_summary_file_on_disk_has_the_shared_columns():
    if SUMMARY_PATH.exists():  # A fresh pod has none yet.
        assert next(csv.reader(SUMMARY_PATH.open(newline=""))) == SUMMARY_COLUMNS


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name in TESTS_THAT_NEED_THE_TRACE and not TRACE_PATH.exists():
            print(f"skipped  {name}: it needs trace/{TRACE_PATH.name}")
        elif name.startswith("test_"):
            test()
            print(f"ok  {name}")
