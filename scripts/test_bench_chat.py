"""Checks for scripts/bench_chat.py. Plain Python, no pytest needed:
python3 scripts/test_bench_chat.py
"""

from bench_chat import (
    ChatSettings,
    ServerActivity,
    find_outlying_runs,
    find_problems,
    parse_server_metric,
    read_chat_settings,
    summarize,
)

SETTINGS = ChatSettings(
    input_tokens=1024,
    output_tokens=512,
    requests_by_concurrency={4: 40},
    run_count=3,
    warmup_requests=8,
    prompts_sha256="",
)
GOOD_RESULT = {"completed": 40, "total_input_tokens": 40 * 1024, "total_output_tokens": 40 * 512}
GOOD_ACTIVITY = ServerActivity(most_requests_running=4, prompt_tokens_from_cache=0, preemptions=0)


def make_run(tokens_per_second: float, tpot_ms: float = 4.0) -> dict:
    return {
        "output_throughput": tokens_per_second,
        "median_tpot_ms": tpot_ms,
        "p99_tpot_ms": 5.0,
        "median_ttft_ms": 100.0,
        "p99_ttft_ms": 200.0,
    }


def test_settings_file_can_be_read():
    settings = read_chat_settings()
    assert settings.requests_by_concurrency == {1: 32, 4: 40, 8: 80, 16: 160, 64: 640, 256: 2560}
    # Longer prompts would fill a prefix-cache block, and runs 2 and 3 would skip part of the prefill.
    assert settings.input_tokens < 1088


def test_good_run_has_no_problems():
    assert find_problems(GOOD_RESULT, GOOD_ACTIVITY, SETTINGS, concurrency=4) == []


def test_each_kind_of_bad_run_is_caught():
    bad_results = [
        {**GOOD_RESULT, "completed": 39},
        {**GOOD_RESULT, "total_input_tokens": 40 * 1024 - 1},
        {**GOOD_RESULT, "total_output_tokens": 40 * 512 - 1},
    ]
    for bad_result in bad_results:
        assert len(find_problems(bad_result, GOOD_ACTIVITY, SETTINGS, concurrency=4)) == 1
    bad_activities = [
        ServerActivity(most_requests_running=3, prompt_tokens_from_cache=0, preemptions=0),
        ServerActivity(most_requests_running=5, prompt_tokens_from_cache=0, preemptions=0),
        ServerActivity(most_requests_running=4, prompt_tokens_from_cache=1088, preemptions=0),
        ServerActivity(most_requests_running=4, prompt_tokens_from_cache=0, preemptions=1),
    ]
    for bad_activity in bad_activities:
        assert len(find_problems(GOOD_RESULT, bad_activity, SETTINGS, concurrency=4)) == 1


def test_summary_is_the_median_not_the_mean():
    summary = summarize([make_run(100), make_run(300), make_run(110)], request_count=640)
    assert summary["output_tokens_per_second"] == 110
    assert summary["output_tokens_per_second_lowest"] == 100
    assert summary["output_tokens_per_second_highest"] == 300


def test_p99_is_left_empty_when_there_are_too_few_requests():
    runs = [make_run(100)] * 3
    assert summarize(runs, request_count=40)["tpot_p99_ms"] is None
    assert summarize(runs, request_count=640)["tpot_p99_ms"] == 5.0


def test_only_runs_more_than_5_percent_off_are_flagged():
    assert find_outlying_runs([make_run(100), make_run(104), make_run(96)]) == []
    assert find_outlying_runs([make_run(100), make_run(100), make_run(94)]) == [
        "run 3 output_tokens_per_second is -6.0% from the median"
    ]


def test_server_metric_is_not_confused_with_a_longer_name():
    metrics_text = (
        "# HELP vllm:num_requests_waiting Number of requests waiting.\n"
        'vllm:num_requests_waiting{engine="0",model_name="m"} 3.0\n'
        'vllm:num_requests_waiting_by_reason{engine="0",reason="capacity"} 2.0\n'
    )
    assert parse_server_metric(metrics_text, "vllm:num_requests_waiting") == 3


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
