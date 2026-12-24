"""Checks for scripts/accuracy.py. Plain Python, no pytest needed:
python3 scripts/test_accuracy.py
"""

import gzip
import json
import math
import random
from collections import Counter, defaultdict

from accuracy import (
    RELAXED_COMMAND_PATTERN,
    find_format_error,
    find_format_error_in_answer,
    kl_divergence_at_one_position,
    last_number_in,
)
from replay import TRACE_PATH

# The recorded trace isn't in every copy of this repo. Without it, this test is skipped.
TESTS_THAT_NEED_THE_TRACE = {"test_agent_rule_finds_the_recorded_format_errors"}
PARIS, THE, A = 1, 2, 3


def to_logprobs(probabilities: dict[int, float]) -> dict[int, float]:
    return {token_id: math.log(probability) for token_id, probability in probabilities.items()}


def test_worked_example_with_a_token_missing_from_the_quantized_list():
    reference = to_logprobs({PARIS: 0.90, THE: 0.04, A: 0.001})
    quantized = to_logprobs({PARIS: 0.86, THE: 0.06})
    by_hand = (
        0.90 * math.log(0.90 / 0.86)
        + 0.04 * math.log(0.04 / 0.06)
        + 0.06 * math.log(0.06 / 0.08)  # everything else; "A" is inside both leftovers
    )
    result = kl_divergence_at_one_position(reference, quantized, top_k=100)
    assert math.isclose(result, by_hand, rel_tol=1e-9), (result, by_hand)
    assert round(result, 4) == 0.0074, result


def test_identical_models_give_exactly_zero():
    same = to_logprobs({PARIS: 0.90, THE: 0.04, A: 0.001})
    assert kl_divergence_at_one_position(same, same, top_k=100) == 0.0


def test_listed_tokens_covering_everything_does_not_crash():
    reference = to_logprobs({PARIS: 0.7, THE: 0.2, A: 0.1})
    quantized = to_logprobs({PARIS: 0.6, THE: 0.3, A: 0.1})
    by_hand = 0.7 * math.log(0.7 / 0.6) + 0.2 * math.log(0.2 / 0.3)
    result = kl_divergence_at_one_position(reference, quantized, top_k=100)
    assert math.isclose(result, by_hand, abs_tol=1e-8), (result, by_hand)


def test_larger_top_k_climbs_toward_the_true_kl_and_never_passes_it():
    """Compare with the exact KL over a whole made-up vocabulary, which a real server can't send."""
    random_generator = random.Random(0)
    for _ in range(200):
        reference_scores = [random_generator.gauss(0, 3) for _ in range(2000)]
        quantized_scores = [score + random_generator.gauss(0, 0.3) for score in reference_scores]
        reference, quantized = (
            {token_id: score - math.log(sum(map(math.exp, scores))) for token_id, score in enumerate(scores)}
            for scores in (reference_scores, quantized_scores)
        )
        true_kl = sum(
            math.exp(reference[token_id]) * (reference[token_id] - quantized[token_id])
            for token_id in reference
        )
        kl_by_top_k = [kl_divergence_at_one_position(reference, quantized, k) for k in (20, 50, 100)]
        assert 0 <= kl_by_top_k[0] <= kl_by_top_k[1] <= kl_by_top_k[2] <= true_kl, (kl_by_top_k, true_kl)


def test_raw_scores_instead_of_logprobs_are_rejected():
    raw_scores = {PARIS: 5.0, THE: 2.0}
    try:
        kl_divergence_at_one_position(raw_scores, raw_scores, top_k=100)
    except ValueError:
        return
    raise AssertionError("raw scores were accepted")


def test_gsm8k_answer_is_the_last_number_in_the_reply():
    assert last_number_in("She sells 9 eggs at $2 each, so 9 * 2 = 18.\n#### 18") == 18
    assert last_number_in("The total is 1,250 dollars.") == 1250
    assert last_number_in("I don't know.") is None
    assert last_number_in("It costs $42.00") == 0  # A known flaw in vLLM's rule, kept on purpose


def test_agent_rule_finds_the_recorded_format_errors():
    """The agent rejected 318 of its 1,426 replies. The same rule on the same replies must agree."""
    copies_by_request_body = defaultdict(list)
    with gzip.open(TRACE_PATH, "rt") as trace_file:
        for line in trace_file:
            record = json.loads(line)
            copies_by_request_body[record["request_body"]].append(record)
    errors = Counter()
    for copies in copies_by_request_body.values():
        used_copy = max(copies, key=lambda record: record["request_received_unix_time"])
        # DeepInfra split the thinking off, so the recorded text is the answer alone. It is None when the
        # reply was all thinking.
        answer = json.loads(used_copy["response_body"])["choices"][0]["message"]["content"] or ""
        errors[find_format_error_in_answer(answer)] += 1
    assert errors == {None: 1108, "no_command_block": 318}, errors


def test_only_the_answer_after_thinking_is_scored():
    command = "```mswea_bash_command\nls -la\n```"
    assert find_format_error(f"Look first.</think>\n\nTHOUGHT: list the files.\n\n{command}") is None
    assert find_format_error(f"Maybe {command}?</think>\n\nTHOUGHT: I'll wait.") == "no_command_block"
    assert find_format_error(f"Still thinking about {command}") == "thinking_never_ended"
    assert find_format_error(f"</think>{command}\n{command}") == "several_command_blocks"
    unclosed_quote = '</think>```mswea_bash_command\necho "hello\n```'
    assert find_format_error(unclosed_quote) == "command_does_not_parse"


def test_relaxed_rule_also_accepts_bash_fences():
    agent_fence = "```mswea_bash_command\nls -la\n```"
    bash_fence = "```bash\nls -la\n```"
    assert find_format_error(f"</think>{bash_fence}") == "no_command_block"
    assert find_format_error(f"</think>{bash_fence}", RELAXED_COMMAND_PATTERN) is None
    assert find_format_error(f"</think>{agent_fence}", RELAXED_COMMAND_PATTERN) is None
    # Still exactly one command, whichever fences are used.
    both_fences = f"</think>{agent_fence}\n{bash_fence}"
    assert find_format_error(both_fences, RELAXED_COMMAND_PATTERN) == "several_command_blocks"
    misspelled_tag = "</think>```swea_bash_command\nls -la\n```"
    assert find_format_error(misspelled_tag, RELAXED_COMMAND_PATTERN) == "no_command_block"
    python_fence = "</think>```python\nprint(1)\n```"
    assert find_format_error(python_fence, RELAXED_COMMAND_PATTERN) == "no_command_block"


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name in TESTS_THAT_NEED_THE_TRACE and not TRACE_PATH.exists():
            print(f"skipped  {name}: it needs trace/{TRACE_PATH.name}")
        elif name.startswith("test_"):
            check()
            print(f"ok  {name}")
