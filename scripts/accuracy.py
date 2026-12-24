"""Measure how far a quantized model drifts from the BF16 reference, in three ways.

KL divergence
-------------
KL(reference || quantized) is the average surprise: when the next token really comes from the
reference, how much less likely did the quantized model think it was? 0 means the two models agree
exactly. The unit is nats (natural log).

Only one server runs at a time, so there are two steps:

1. collect: send both fixed texts to the running server and save its 100 most likely next tokens at
   every scored position. Do this once per server. The server needs --max-logprobs 100.
       python3 scripts/accuracy.py collect --label bf16
2. compare: compute KL between two saved labels. This needs no server or GPU.
       python3 scripts/accuracy.py compare --reference bf16 --quantized fp4-marlin --results-folder <folder>

GSM8K
-----
1,319 grade-school math problems, scored right or wrong. It is less sensitive than KL, but shows
whether the drift changes real answers. It follows vLLM's own tests/evals/gsm8k, so scores can be
compared with published ones: five worked examples, then the question, no chat template, the most
likely token every time, and the last number in the reply is the answer.
    python3 scripts/accuracy.py gsm8k --label fp4-marlin --results-folder <folder>

Format error rate
-----------------
The share of the coding agent's replies it could not have run. mini-SWE-agent's only tool is bash,
written as a plain-text block, so this is its version of tool-call validity. Each of the 1,426 recorded
prompts from trace/ is sent as the agent sent it, and the reply is scored as the agent would have:
exactly one mswea_bash_command block after the thinking, and the command must pass `bash -n`. Replies are
sampled with the agent's settings. Each prompt has a fixed seed, the same on every server, so most random
draws match and a difference between two servers comes from the weights.
    python3 scripts/accuracy.py format-errors --label fp4-marlin --results-folder <folder>

That is the strict rate. The relaxed rate also accepts an ordinary bash fence, which the agent would
reject, so it shows whether the model wrote one usable command under either tag.
This scores every saved reply in results/raw/ both ways, without a server or GPU:
    python3 scripts/accuracy.py rescore-format-errors

KL and GSM8K read fixed inputs made by scripts/build_accuracy_inputs.py. Check the calculations with:
    python3 scripts/test_accuracy.py
"""

import argparse
import ast
import csv
import gzip
import hashlib
import json
import math
import re
import statistics
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import httpx
import numpy as np

from replay import Session, check_trace, load_trace_sessions, read_replay_settings

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
INPUTS_DIRECTORY = PROJECT_DIRECTORY / "env" / "accuracy_inputs"
# About 300 MB per label, so this folder is gitignored. The KL results go in results/raw/.
COLLECTED_DIRECTORY = PROJECT_DIRECTORY / "runs" / "accuracy"
RAW_RESULTS_DIRECTORY = PROJECT_DIRECTORY / "results" / "raw"
# Computed from the saved replies, so unlike results/raw/ it is rewritten each time.
FORMAT_ERROR_RATES_PATH = PROJECT_DIRECTORY / "results" / "format_error_rates.csv"

TEXT_NAMES = ("wikitext2", "agent_trace")
COLLECTED_TOP_K = 100
# 100 is enough if KL changes by less than 1% from 50 to 100. 20 is close to issue #72288's method.
COMPARED_TOP_KS = (20, 50, 100)

# Even at temperature 0, scores move between runs, because requests are batched differently each time.
GSM8K_RUN_COUNT = 3
GSM8K_CONCURRENT_REQUESTS = 64
# These two are vLLM's settings. "Question" stops the model from inventing the next problem.
GSM8K_MAXIMUM_OUTPUT_TOKENS = 256
GSM8K_STOP_TEXTS = ["Question", "Assistant:", "<|separator|>"]

FORMAT_ERROR_RUN_COUNT = 3
# The agent sent no sampling settings, so a vLLM server would use the checkpoint's own:
# generation_config.json, the same in the FP4 and BF16 checkpoints. They are written out here so the
# request decides them, not a server flag.
AGENT_SAMPLING_SETTINGS = {"temperature": 1.0, "top_k": 20, "top_p": 0.95}
# 1.6 times the longest recorded reply (10,287 tokens). A reply cut off here has no command, so it counts
# as an error, as it would have for the agent.
FORMAT_ERROR_MAXIMUM_OUTPUT_TOKENS = 16_384
# mini-SWE-agent 2.4.6's own rule (models/openrouter_textbased_model.py): it runs a reply only if this
# finds exactly one command in it.
AGENT_COMMAND_PATTERN = re.compile(r"```mswea_bash_command\s*\n(.*?)\n```", re.DOTALL)
# The same rule, but an ordinary bash fence counts too. A misspelled tag, such as swea_bash_command, is
# still an error, because the model failed to copy the tag it was given.
RELAXED_COMMAND_PATTERN = re.compile(r"```(?:mswea_bash_command|bash)\s*\n(.*?)\n```", re.DOTALL)
THINKING_END = "</think>"

# Rounding can leave a leftover of zero or just below it, and log(0) is undefined.
MINIMUM_LEFTOVER_PROBABILITY = 1e-10

# Kept probabilities may add up to slightly more than 1 from rounding, but never by this much.
MAXIMUM_ROUNDING_ERROR = 1e-3


def keep_most_likely_tokens(token_logprobs: dict[int, float], top_k: int) -> dict[int, float]:
    most_likely_first = sorted(token_logprobs.items(), key=lambda item: item[1], reverse=True)
    return dict(most_likely_first[:top_k])


def leftover_probability(kept_probabilities: list[float]) -> float:
    """The "everything else" bucket: whatever the kept tokens don't account for."""
    leftover = 1.0 - sum(kept_probabilities)
    if leftover < -MAXIMUM_ROUNDING_ERROR:
        raise ValueError(
            f"Kept probabilities add up to {1.0 - leftover:.4f}, more than 1. "
            "Are the inputs really log-probabilities?"
        )
    return max(leftover, MINIMUM_LEFTOVER_PROBABILITY)


def kl_divergence_at_one_position(
    reference_logprobs: dict[int, float],
    quantized_logprobs: dict[int, float],
    top_k: int,
) -> float:
    """KL(reference || quantized) for one next-token prediction, in nats.

    Both inputs map token id -> log-probability and may hold more than top_k tokens.
    """
    # Cut each list on its own, so a smaller top_k loses the same tokens a real smaller run would.
    reference_top = keep_most_likely_tokens(reference_logprobs, top_k)
    quantized_top = keep_most_likely_tokens(quantized_logprobs, top_k)

    # Keep only tokens both models listed. The rest land in each model's leftover bucket, so both
    # sides describe the same set of outcomes and both add up to 1.
    shared_token_ids = reference_top.keys() & quantized_top.keys()
    reference_probabilities = [math.exp(reference_top[token_id]) for token_id in shared_token_ids]
    quantized_probabilities = [math.exp(quantized_top[token_id]) for token_id in shared_token_ids]

    reference_probabilities.append(leftover_probability(reference_probabilities))
    quantized_probabilities.append(leftover_probability(quantized_probabilities))

    return sum(
        reference_probability * math.log(reference_probability / quantized_probability)
        for reference_probability, quantized_probability in zip(
            reference_probabilities, quantized_probabilities, strict=True
        )
    )


def inputs_path(text_name: str) -> Path:
    return INPUTS_DIRECTORY / f"{text_name}.json.gz"


def read_inputs(text_name: str) -> list[dict]:
    return json.loads(gzip.decompress(inputs_path(text_name).read_bytes()))


def inputs_sha256(text_name: str) -> str:
    return hashlib.sha256(inputs_path(text_name).read_bytes()).hexdigest()


def get_json(client: httpx.Client, path: str) -> dict:
    response = client.get(path)
    response.raise_for_status()
    return response.json()


def describe_server(client: httpx.Client, label: str) -> dict:
    server_details = {
        "label": label,
        "model": get_json(client, "/v1/models")["data"][0]["id"],
        "vllm_version": get_json(client, "/version")["version"],
    }
    print(f"{label}: {server_details['model']} on vLLM {server_details['vllm_version']}")
    return server_details


def request_completion(client: httpx.Client, request_body: dict) -> dict:
    response = client.post("/v1/completions", json=request_body)
    if response.status_code != 200:
        raise RuntimeError(f"Server answered {response.status_code}: {response.text[:1000]}")
    return response.json()["choices"][0]


def request_prompt_logprobs(
    client: httpx.Client, model_name: str, token_ids: list[int]
) -> list[dict[str, dict] | None]:
    """Ask the server how it would have predicted each token of the prompt.

    Entry i holds the predictions for token i, made from the tokens before it. Entry 0 is None.
    """
    request_body = {
        "model": model_name,
        "prompt": token_ids,
        "prompt_logprobs": COLLECTED_TOP_K,
        "max_tokens": 1,  # We only want the prompt scored, but the server must generate something.
        "temperature": 0,
    }
    prompt_logprobs = request_completion(client, request_body)["prompt_logprobs"]
    if len(prompt_logprobs) != len(token_ids):
        raise RuntimeError(f"Sent {len(token_ids)} tokens, got {len(prompt_logprobs)} predictions")
    return prompt_logprobs


def most_likely_tokens_as_arrays(prediction: dict[str, dict]) -> tuple[list[int], list[float]]:
    """The server adds the real next token when it isn't in the top 100; the cut drops it again."""
    logprobs = {int(token_id): entry["logprob"] for token_id, entry in prediction.items()}
    top = keep_most_likely_tokens(logprobs, COLLECTED_TOP_K)
    if len(top) != COLLECTED_TOP_K:
        raise RuntimeError(f"Expected {COLLECTED_TOP_K} tokens at each position, got {len(top)}")
    return list(top.keys()), list(top.values())


def collect(server_url: str, label: str) -> None:
    output_directory = COLLECTED_DIRECTORY / label
    if output_directory.exists():
        raise SystemExit(f"{output_directory} already exists. Use a new label or delete it first.")

    # One prompt at a time: no timeout, since a 50,000-token prompt returns hundreds of MB.
    with httpx.Client(base_url=server_url, timeout=None) as client:
        server_details = describe_server(client, label)
        collected_by_text = {}
        for text_name in TEXT_NAMES:
            prompts = read_inputs(text_name)
            token_id_rows, logprob_rows, prompt_indexes = [], [], []
            text_start_time = time.monotonic()
            for prompt_index, prompt in enumerate(prompts):
                prompt_logprobs = request_prompt_logprobs(
                    client, server_details["model"], prompt["token_ids"]
                )
                for position in prompt["scored_positions"]:
                    token_ids, logprobs = most_likely_tokens_as_arrays(prompt_logprobs[position])
                    token_id_rows.append(np.array(token_ids, dtype=np.int32))
                    logprob_rows.append(np.array(logprobs, dtype=np.float32))
                    prompt_indexes.append(prompt_index)
                elapsed_seconds = time.monotonic() - text_start_time
                print(f"  {text_name} {prompt_index + 1}/{len(prompts)}, {elapsed_seconds:.0f} s", flush=True)
            collected_by_text[text_name] = {
                "token_ids": np.stack(token_id_rows),
                "logprobs": np.stack(logprob_rows),
                "prompt_indexes": np.array(prompt_indexes, dtype=np.int32),
            }

    # Save only once everything has arrived, so a label on disk is always complete.
    output_directory.mkdir(parents=True)
    for text_name, arrays in collected_by_text.items():
        np.savez(output_directory / f"{text_name}.npz", **arrays)
    server_details["inputs_sha256"] = {text_name: inputs_sha256(text_name) for text_name in TEXT_NAMES}
    (output_directory / "server.json").write_text(json.dumps(server_details, indent=2) + "\n")
    print(f"Saved to {output_directory}")


def compare_one_text(reference_label: str, quantized_label: str, text_name: str) -> dict:
    reference = np.load(COLLECTED_DIRECTORY / reference_label / f"{text_name}.npz")
    quantized = np.load(COLLECTED_DIRECTORY / quantized_label / f"{text_name}.npz")
    prompt_indexes = reference["prompt_indexes"]

    kl_by_top_k = {top_k: np.empty(len(prompt_indexes)) for top_k in COMPARED_TOP_KS}
    saved_rows = zip(
        reference["token_ids"],
        reference["logprobs"],
        quantized["token_ids"],
        quantized["logprobs"],
        strict=True,
    )
    for row, (reference_ids, reference_values, quantized_ids, quantized_values) in enumerate(saved_rows):
        reference_logprobs = dict(zip(reference_ids.tolist(), reference_values.tolist(), strict=True))
        quantized_logprobs = dict(zip(quantized_ids.tolist(), quantized_values.tolist(), strict=True))
        for top_k in COMPARED_TOP_KS:
            kl_by_top_k[top_k][row] = kl_divergence_at_one_position(
                reference_logprobs, quantized_logprobs, top_k
            )

    kl_per_position = kl_by_top_k[COLLECTED_TOP_K]
    return {
        "scored_tokens": len(prompt_indexes),
        "mean_kl_by_top_k": {str(top_k): float(values.mean()) for top_k, values in kl_by_top_k.items()},
        # One mean per window or session, so two quantized paths can later be compared pair by pair.
        "mean_kl_per_prompt": (
            np.bincount(prompt_indexes, kl_per_position) / np.bincount(prompt_indexes)
        ).tolist(),
    }


def compare(reference_label: str, quantized_label: str, results_folder: Path) -> None:
    results_path = results_folder / "kl.json"
    if results_path.exists():
        raise SystemExit(f"{results_path} already exists, and results are never overwritten.")

    reference_server, quantized_server = (
        json.loads((COLLECTED_DIRECTORY / label / "server.json").read_text())
        for label in (reference_label, quantized_label)
    )
    for must_match in ("vllm_version", "inputs_sha256"):
        if reference_server[must_match] != quantized_server[must_match]:
            raise SystemExit(f"{reference_label} and {quantized_label} have a different {must_match}.")

    results = {"reference": reference_server, "quantized": quantized_server, "unit": "nats", "texts": {}}
    print(f"KL({reference_label} || {quantized_label}) in nats, lower is better")
    for text_name in TEXT_NAMES:
        text_results = compare_one_text(reference_label, quantized_label, text_name)
        results["texts"][text_name] = text_results
        kl_text = "  ".join(
            f"top {top_k}: {kl:.6f}" for top_k, kl in text_results["mean_kl_by_top_k"].items()
        )
        print(f"  {text_name:12} {kl_text}  ({text_results['scored_tokens']:,} tokens)")

    results_folder.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved to {results_path}")


def last_number_in(text: str) -> int | None:
    """vLLM's scoring rule, kept as it is so scores stay comparable. None means no usable number.

    It reads digits only, so "$42.00" counts as 0, not 42. Every model is scored the same way.
    """
    numbers = re.findall(r"\d+", text.replace(",", ""))
    if not numbers:
        return None
    try:
        return ast.literal_eval(numbers[-1])
    except SyntaxError:  # A number like "07"
        return None


def run_gsm8k_once(client: httpx.Client, model_name: str, questions: list[dict]) -> dict:
    def answer_question(question: dict) -> dict:
        request_body = {
            "model": model_name,
            "prompt": question["prompt"],
            "max_tokens": GSM8K_MAXIMUM_OUTPUT_TOKENS,
            "stop": GSM8K_STOP_TEXTS,
            "temperature": 0,
        }
        return request_completion(client, request_body)

    run_start_time = time.monotonic()
    # Results come back in question order. A failed request stops the run instead of counting as wrong.
    with ThreadPoolExecutor(max_workers=GSM8K_CONCURRENT_REQUESTS) as pool:
        replies = list(pool.map(answer_question, questions))

    answers = [last_number_in(reply["text"]) for reply in replies]
    is_correct = [
        answer == question["correct_answer"] for answer, question in zip(answers, questions, strict=True)
    ]
    return {
        "accuracy": sum(is_correct) / len(questions),
        "replies_without_a_number": answers.count(None),
        "replies_cut_off_at_token_limit": sum(reply["finish_reason"] == "length" for reply in replies),
        "seconds": round(time.monotonic() - run_start_time, 1),
        # One entry per question, so two servers can later be compared question by question.
        "is_correct": is_correct,
        "reply_texts": [reply["text"] for reply in replies],
    }


def gsm8k(server_url: str, label: str, results_folder: Path) -> None:
    results_path = results_folder / "gsm8k.json"
    if results_path.exists():
        raise SystemExit(f"{results_path} already exists, and results are never overwritten.")

    questions = read_inputs("gsm8k")
    # Open a new connection for each request. With 64 threads sharing reused connections, httpx can close
    # one that another thread is about to use, and the run hangs.
    one_connection_per_request = {"Connection": "close"}
    with httpx.Client(base_url=server_url, timeout=600, headers=one_connection_per_request) as client:
        server_details = describe_server(client, label)
        runs = []
        for run_number in range(1, GSM8K_RUN_COUNT + 1):
            run = run_gsm8k_once(client, server_details["model"], questions)
            runs.append(run)
            print(
                f"  run {run_number}: {run['accuracy']:.2%} of {len(questions):,} right, "
                f"{run['replies_without_a_number']} without a number, "
                f"{run['replies_cut_off_at_token_limit']} cut off, {run['seconds']} s",
                flush=True,
            )

    accuracies = [run["accuracy"] for run in runs]
    results = {
        "server": server_details,
        "inputs_sha256": inputs_sha256("gsm8k"),
        "concurrent_requests": GSM8K_CONCURRENT_REQUESTS,
        "maximum_output_tokens": GSM8K_MAXIMUM_OUTPUT_TOKENS,
        "median_accuracy": statistics.median(accuracies),
        "lowest_accuracy": min(accuracies),
        "highest_accuracy": max(accuracies),
        "runs": runs,
    }
    print(f"  median {results['median_accuracy']:.2%}, from {min(accuracies):.2%} to {max(accuracies):.2%}")
    results_folder.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results) + "\n")
    print(f"Saved to {results_path}")


def answer_after_thinking(reply_text: str) -> str | None:
    """The part of a reply the agent reads, or None if the model never finished thinking.

    The server runs without a reasoning parser, so the thinking comes back inside the text and ends with
    </think>. When the trace was recorded, DeepInfra split the thinking off, and the agent saw only the
    answer. So a command the model writes while thinking must not count.
    """
    if THINKING_END not in reply_text:
        return None
    return reply_text.rsplit(THINKING_END, 1)[1]


@cache  # Rescoring checks the same commands under both rules, and each check starts a process.
def command_parses(command: str) -> bool:
    # bash -n reads the command without running it, and fails on a syntax error such as an unclosed quote.
    return subprocess.run(["bash", "-n"], input=command, text=True, capture_output=True).returncode == 0


def find_format_error_in_answer(
    answer: str, command_pattern: re.Pattern[str] = AGENT_COMMAND_PATTERN
) -> str | None:
    """None if this answer holds exactly one command that parses; otherwise what is wrong with it.

    With the default pattern, that is whether the agent could run it.
    """
    commands = [command.strip() for command in command_pattern.findall(answer)]
    if not commands:
        return "no_command_block"
    if len(commands) > 1:
        return "several_command_blocks"
    if not command_parses(commands[0]):
        return "command_does_not_parse"
    return None


def find_format_error(
    reply_text: str, command_pattern: re.Pattern[str] = AGENT_COMMAND_PATTERN
) -> str | None:
    answer = answer_after_thinking(reply_text)
    if answer is None:
        return "thinking_never_ended"
    return find_format_error_in_answer(answer, command_pattern)


def write_agent_replies(server_url: str, model_name: str, session: Session, first_seed: int) -> list[dict]:
    """Send one session's prompts in order, so each turn finds the previous one's prompt in the cache."""
    replies = []
    # Its own connection, so no two threads ever share one.
    with httpx.Client(base_url=server_url, timeout=600) as client:
        for turn_index, turn in enumerate(session.turns):
            request_body = {
                "model": model_name,
                "messages": turn.messages,
                "max_tokens": FORMAT_ERROR_MAXIMUM_OUTPUT_TOKENS,
                "seed": first_seed + turn_index,
                **AGENT_SAMPLING_SETTINGS,
            }
            response = client.post("/v1/chat/completions", json=request_body)
            if response.status_code != 200:
                raise RuntimeError(f"Server answered {response.status_code}: {response.text[:1000]}")
            result = response.json()
            if result["usage"]["prompt_tokens"] != turn.recorded_prompt_tokens:
                raise RuntimeError(
                    f"{session.name} turn {turn_index}: the server built a prompt of "
                    f"{result['usage']['prompt_tokens']:,} tokens, but the agent's had "
                    f"{turn.recorded_prompt_tokens:,}"
                )
            choice = result["choices"][0]
            if choice["message"].get("reasoning") or choice["message"].get("reasoning_content"):
                raise RuntimeError("The server split off the thinking. This test expects it in the text.")
            replies.append(
                {
                    "text": choice["message"]["content"] or "",
                    "finish_reason": choice["finish_reason"],
                    "completion_tokens": result["usage"]["completion_tokens"],
                }
            )
    return replies


def run_format_errors_once(
    server_url: str, model_name: str, sessions: list[Session], run_index: int
) -> dict:
    prompt_count = sum(len(session.turns) for session in sessions)
    # Prompts are numbered session by session, turn by turn. Prompt i of run r gets seed
    # r * prompt_count + i, on every server.
    first_seeds, next_seed = [], run_index * prompt_count
    for session in sessions:
        first_seeds.append(next_seed)
        next_seed += len(session.turns)

    run_start_time = time.monotonic()
    # Every session at once, each one turn at a time. A failed request stops the run.
    with ThreadPoolExecutor(max_workers=len(sessions)) as pool:
        futures = [
            pool.submit(write_agent_replies, server_url, model_name, session, first_seed)
            for session, first_seed in zip(sessions, first_seeds, strict=True)
        ]
        replies = [reply for future in futures for reply in future.result()]

    format_errors = [find_format_error(reply["text"]) for reply in replies]
    errors_by_kind = Counter(error for error in format_errors if error is not None)
    return {
        "format_error_rate": sum(errors_by_kind.values()) / len(replies),
        "errors_by_kind": dict(errors_by_kind.most_common()),
        "replies_cut_off_at_token_limit": sum(reply["finish_reason"] == "length" for reply in replies),
        "seconds": round(time.monotonic() - run_start_time, 1),
        "first_seed": run_index * prompt_count,
        # One entry per prompt, in the same order on every server, so two servers can later be
        # compared prompt by prompt.
        "format_errors": format_errors,
        "completion_tokens": [reply["completion_tokens"] for reply in replies],
        "reply_texts": [reply["text"] for reply in replies],
    }


def format_errors(server_url: str, label: str, results_folder: Path) -> None:
    # Reply texts, thinking included, are several MB per run, so the file is compressed.
    results_path = results_folder / "format_errors.json.gz"
    if results_path.exists():
        raise SystemExit(f"{results_path} already exists, and results are never overwritten.")

    trace_sha256 = read_replay_settings().trace_sha256
    check_trace(trace_sha256)
    sessions = load_trace_sessions()
    prompt_count = sum(len(session.turns) for session in sessions)
    with httpx.Client(base_url=server_url, timeout=30) as client:
        server_details = describe_server(client, label)
    print(f"  {prompt_count:,} recorded prompts; the agent's own replies had 318 format errors (22.3%)")

    runs = []
    for run_index in range(FORMAT_ERROR_RUN_COUNT):
        run = run_format_errors_once(server_url, server_details["model"], sessions, run_index)
        runs.append(run)
        print(
            f"  run {run_index + 1}: {run['format_error_rate']:.2%} format errors {run['errors_by_kind']}, "
            f"{run['replies_cut_off_at_token_limit']} cut off, {run['seconds']} s",
            flush=True,
        )

    rates = [run["format_error_rate"] for run in runs]
    results = {
        "server": server_details,
        "trace_sha256": trace_sha256,
        "prompts": [
            {"session": session.name, "turn": turn_index}
            for session in sessions
            for turn_index in range(len(session.turns))
        ],
        "sampling_settings": AGENT_SAMPLING_SETTINGS,
        "maximum_output_tokens": FORMAT_ERROR_MAXIMUM_OUTPUT_TOKENS,
        "median_format_error_rate": statistics.median(rates),
        "lowest_format_error_rate": min(rates),
        "highest_format_error_rate": max(rates),
        "runs": runs,
    }
    print(f"  median {results['median_format_error_rate']:.2%}, from {min(rates):.2%} to {max(rates):.2%}")
    results_folder.mkdir(parents=True, exist_ok=True)
    # mtime=0 keeps the file the same if the same results are written again.
    results_path.write_bytes(gzip.compress(json.dumps(results).encode(), mtime=0))
    print(f"Saved to {results_path}")


def rescore_saved_format_errors() -> None:
    """Score every saved reply with the strict and the relaxed rule, and write both rates to one table."""
    command_patterns = {"strict": AGENT_COMMAND_PATTERN, "relaxed": RELAXED_COMMAND_PATTERN}

    rows = []
    for replies_path in sorted(RAW_RESULTS_DIRECTORY.glob("*/format_errors.json.gz")):
        saved = json.loads(gzip.decompress(replies_path.read_bytes()))
        label = saved["server"]["label"]
        print(label)
        for rule, command_pattern in command_patterns.items():
            rates, errors_by_kind = [], Counter()
            for run_index, run in enumerate(saved["runs"]):
                # Each check starts a bash process, so threads make this several times faster.
                with ThreadPoolExecutor() as pool:
                    errors = list(
                        pool.map(lambda text: find_format_error(text, command_pattern), run["reply_texts"])
                    )
                if rule == "strict" and errors != run["format_errors"]:
                    raise RuntimeError(
                        f"{replies_path} run {run_index + 1}: the strict rule no longer gives the saved errors"
                    )
                rates.append(sum(error is not None for error in errors) / len(errors))
                errors_by_kind.update(error for error in errors if error is not None)
            rows.append(
                {
                    "label": label,
                    "rule": rule,
                    "runs": len(rates),
                    "format_error_rate_median": statistics.median(rates),
                    "format_error_rate_lowest": min(rates),
                    "format_error_rate_highest": max(rates),
                    "results_folder": replies_path.parent.name,
                }
            )
            print(
                f"  {rule}: median {statistics.median(rates):.2%}, from {min(rates):.2%} to {max(rates):.2%}, "
                f"all runs: {dict(errors_by_kind.most_common())}",
                flush=True,
            )

    if not rows:
        raise SystemExit(f"No format_errors.json.gz files in {RAW_RESULTS_DIRECTORY}")
    with FORMAT_ERROR_RATES_PATH.open("w", newline="") as rates_file:
        writer = csv.DictWriter(rates_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved to {FORMAT_ERROR_RATES_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subcommands = parser.add_subparsers(dest="subcommand", required=True)

    collect_parser = subcommands.add_parser("collect", help="save the running server's predictions")
    collect_parser.add_argument("--label", required=True, help="a name for this server, such as fp4-marlin")
    collect_parser.add_argument("--server-url", default="http://localhost:8000")

    compare_parser = subcommands.add_parser("compare", help="compute KL between two saved labels")
    compare_parser.add_argument("--reference", required=True)
    compare_parser.add_argument("--quantized", required=True)
    compare_parser.add_argument("--results-folder", required=True, type=Path)

    gsm8k_parser = subcommands.add_parser("gsm8k", help="score the running server on math problems")
    gsm8k_parser.add_argument("--label", required=True, help="a name for this server, such as fp4-marlin")
    gsm8k_parser.add_argument("--results-folder", required=True, type=Path)
    gsm8k_parser.add_argument("--server-url", default="http://localhost:8000")

    format_errors_parser = subcommands.add_parser(
        "format-errors", help="score the running server's replies to the recorded agent prompts"
    )
    format_errors_parser.add_argument("--label", required=True, help="a name for this server")
    format_errors_parser.add_argument("--results-folder", required=True, type=Path)
    format_errors_parser.add_argument("--server-url", default="http://localhost:8000")

    subcommands.add_parser(
        "rescore-format-errors", help="score the saved replies with the strict and the relaxed rule"
    )

    arguments = parser.parse_args()
    if arguments.subcommand == "collect":
        collect(arguments.server_url, arguments.label)
    elif arguments.subcommand == "gsm8k":
        gsm8k(arguments.server_url, arguments.label, arguments.results_folder)
    elif arguments.subcommand == "format-errors":
        format_errors(arguments.server_url, arguments.label, arguments.results_folder)
    elif arguments.subcommand == "rescore-format-errors":
        rescore_saved_format_errors()
    else:
        compare(arguments.reference, arguments.quantized, arguments.results_folder)


if __name__ == "__main__":
    main()
