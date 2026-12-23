# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers==5.27.1", "jinja2==3.1.6", "datasets", "httpx==0.29.0"]
# ///
"""Build the fixed inputs for both accuracy tests.

Run once and keep the output. Every server then gets exactly the same input:
    uv run scripts/build_accuracy_inputs.py

For the KL test, two texts that are already split into token ids:

- wikitext2: the first 98 windows of 2,048 tokens from the Wikitext-2 test split. Every token is
  scored except the first of each window, which has nothing before it to predict it from.
- agent_trace: the longest prompt of each of the 30 recorded sessions. It already contains every
  earlier turn, so no text is counted twice. The whole prompt is fed to the model, but only the
  tokens the model wrote are scored, not the task or the command output.

Qwen's chat template drops the reasoning of earlier turns, so agent_trace scores visible replies only.

For GSM8K, all 1,319 test questions. Each prompt starts with the first five training questions and
their answers, worded exactly as in vLLM's tests/evals/gsm8k. Every answer starts with an empty
thinking block. Without it the model starts to think, and runs out of tokens before it answers.
"""

import gzip
import json
from pathlib import Path

from accuracy import last_number_in
from datasets import load_dataset
from transformers import AutoTokenizer

REFERENCE_MODEL = "Qwen/Qwen3.6-35B-A3B"
REFERENCE_MODEL_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_WINDOW_COUNT = 98
WIKITEXT_WINDOW_TOKENS = 2048
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_WORKED_EXAMPLE_COUNT = 5
# What Qwen's chat template writes when thinking is off. Same text as vLLM PR #63829, whose scores for
# this model we compare with.
GSM8K_EMPTY_THINKING_BLOCK = " <think>\n\n</think>\n\n"

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
TRACE_PATH = PROJECT_DIRECTORY / "trace" / "requests.jsonl.gz"
OUTPUT_DIRECTORY = PROJECT_DIRECTORY / "env" / "accuracy_inputs"


def build_wikitext_prompts(tokenizer) -> list[dict]:
    lines = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split="test", revision=WIKITEXT_REVISION
    )["text"]
    token_ids = tokenizer("\n\n".join(lines), add_special_tokens=False)["input_ids"]
    prompts = []
    for window_index in range(WIKITEXT_WINDOW_COUNT):
        start = window_index * WIKITEXT_WINDOW_TOKENS
        window = token_ids[start : start + WIKITEXT_WINDOW_TOKENS]
        if len(window) != WIKITEXT_WINDOW_TOKENS:
            raise ValueError(f"Wikitext-2 ran out of tokens at window {window_index}")
        prompts.append(
            {
                "name": f"window-{window_index:02d}",
                "token_ids": window,
                "scored_positions": list(range(1, len(window))),
            }
        )
    return prompts


def longest_message_list_per_session() -> list[list[dict]]:
    """A session is identified by its first user message, which holds the task statement."""
    longest_by_task: dict[str, list[dict]] = {}
    with gzip.open(TRACE_PATH, "rt") as trace_file:
        for line in trace_file:
            messages = json.loads(json.loads(line)["request_body"])["messages"]
            task = next(message["content"] for message in messages if message["role"] == "user")
            if len(messages) > len(longest_by_task.get(task, [])):
                longest_by_task[task] = messages
    return list(longest_by_task.values())


def build_agent_trace_prompts(tokenizer) -> list[dict]:
    prompts = []
    for session_index, messages in enumerate(longest_message_list_per_session()):
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True
        )
        scored_positions = [
            position
            for position, model_wrote_it in enumerate(rendered["assistant_masks"])
            if model_wrote_it
        ]
        prompts.append(
            {
                "name": f"session-{session_index:02d}",
                # Nothing after the last scored token can affect it, so don't send it.
                "token_ids": rendered["input_ids"][: scored_positions[-1] + 1],
                "scored_positions": scored_positions,
            }
        )
    return prompts


def build_gsm8k_questions() -> list[dict]:
    dataset = load_dataset("openai/gsm8k", "main", revision=GSM8K_REVISION)
    worked_examples = "".join(
        f"Question: {example['question']}\n"
        f"Answer:{GSM8K_EMPTY_THINKING_BLOCK} {example['answer']}\n\n"
        for example in dataset["train"].select(range(GSM8K_WORKED_EXAMPLE_COUNT))
    )
    return [
        {
            "prompt": (
                f"{worked_examples}Question: {question['question']}\n"
                f"Answer:{GSM8K_EMPTY_THINKING_BLOCK}"
            ),
            # Every answer ends with "#### <number>".
            "correct_answer": last_number_in(question["answer"]),
        }
        for question in dataset["test"]
    ]


def write_inputs(name: str, inputs: list[dict]) -> None:
    # mtime=0 keeps the file identical when it is rebuilt.
    compressed = gzip.compress(json.dumps(inputs).encode(), mtime=0)
    (OUTPUT_DIRECTORY / f"{name}.json.gz").write_bytes(compressed)


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(REFERENCE_MODEL, revision=REFERENCE_MODEL_REVISION)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for text_name, prompts in (
        ("wikitext2", build_wikitext_prompts(tokenizer)),
        ("agent_trace", build_agent_trace_prompts(tokenizer)),
    ):
        write_inputs(text_name, prompts)
        print(
            f"{text_name}: {len(prompts)} prompts, "
            f"{sum(len(prompt['token_ids']) for prompt in prompts):,} tokens, "
            f"{sum(len(prompt['scored_positions']) for prompt in prompts):,} scored"
        )
    questions = build_gsm8k_questions()
    write_inputs("gsm8k", questions)
    print(f"gsm8k: {len(questions):,} questions")


if __name__ == "__main__":
    main()
