# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers==5.27.1", "jinja2==3.1.6", "httpx==0.29.0"]
# ///
"""Build the fixed prompts for the chat speed benchmark.

Run once on the pod. It downloads ShareGPT (673 MB), a collection of real ChatGPT conversations:
    uv run scripts/build_chat_prompts.py

Each prompt is one user message: the text of one conversation, cut so that the whole prompt, chat
template included, is exactly CHAT_INPUT_TOKENS long. The text is real because the model picks its
experts based on the text, and made-up tokens may not spread over the experts the way real ones do.

The output isn't committed, because it holds people's conversations. The same ShareGPT version always
gives the same file, and env/bench.env holds its fingerprint (sha256).
"""

import hashlib
import json
import random
from pathlib import Path

from bench_chat import CHAT_PROMPTS_PATH, read_chat_settings
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

# The FP4 and BF16 versions share this tokenizer.
TOKENIZER_MODEL = "Qwen/Qwen3.6-35B-A3B"
TOKENIZER_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
SHAREGPT_REPOSITORY = "anon8231489123/ShareGPT_Vicuna_unfiltered"
SHAREGPT_REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
SHAREGPT_FILE_NAME = "ShareGPT_V3_unfiltered_cleaned_split.json"
# ShareGPT stores long conversations as several neighboring entries. Shuffling spreads them out.
SHUFFLE_SEED = 0


def render_user_message(tokenizer, text: str) -> str:
    """The exact text the model sees when a user sends this message."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def build_one_prompt(tokenizer, conversation_text: str, prompt_tokens: int) -> str | None:
    """Returns None if this conversation can't give a prompt of exactly the right length."""
    template_tokens = count_tokens(tokenizer, render_user_message(tokenizer, ""))
    message_tokens = prompt_tokens - template_tokens
    token_ids = tokenizer(conversation_text, add_special_tokens=False)["input_ids"]
    if len(token_ids) < message_tokens:
        return None
    prompt = render_user_message(tokenizer, tokenizer.decode(token_ids[:message_tokens]))
    # A cut can land inside a character or next to a space the template trims. Turning the text back into
    # tokens then gives a slightly different count, so check it.
    return prompt if count_tokens(tokenizer, prompt) == prompt_tokens else None


def build_prompts(tokenizer, conversations: list[dict], prompt_count: int, prompt_tokens: int) -> list[str]:
    shuffled = list(conversations)
    random.Random(SHUFFLE_SEED).shuffle(shuffled)
    prompts = []
    for conversation in shuffled:
        if len(prompts) == prompt_count:
            break
        conversation_text = "\n\n".join(turn["value"] for turn in conversation["conversations"])
        prompt = build_one_prompt(tokenizer, conversation_text, prompt_tokens)
        if prompt is not None:
            prompts.append(prompt)
    if len(prompts) < prompt_count:
        raise ValueError(f"Needed {prompt_count} prompts, but ShareGPT only gave {len(prompts)}")
    return prompts


def to_sharegpt_format(prompts: list[str]) -> str:
    """The benchmark's other file format needs pandas, which the pinned environment doesn't have.

    The loader skips entries with fewer than two turns, so each gets a reply that is never used.
    """
    entries = [{"conversations": [{"value": prompt}, {"value": "unused"}]} for prompt in prompts]
    return json.dumps(entries)


def main() -> None:
    settings = read_chat_settings()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL, revision=TOKENIZER_REVISION)
    sharegpt_path = hf_hub_download(
        SHAREGPT_REPOSITORY, SHAREGPT_FILE_NAME, revision=SHAREGPT_REVISION, repo_type="dataset"
    )
    conversations = json.loads(Path(sharegpt_path).read_text(encoding="utf-8"))
    prompts = build_prompts(
        tokenizer,
        conversations,
        prompt_count=max(settings.requests_by_concurrency.values()),
        prompt_tokens=settings.input_tokens,
    )
    file_contents = to_sharegpt_format(prompts).encode()
    # On the pod only env/ and scripts/ are copied, so runs/ may not exist yet.
    CHAT_PROMPTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHAT_PROMPTS_PATH.write_bytes(file_contents)
    print(f"Saved {len(prompts):,} prompts of {settings.input_tokens:,} tokens to {CHAT_PROMPTS_PATH}")
    print("Put this line in env/bench.env:")
    print(f"CHAT_PROMPTS_SHA256={hashlib.sha256(file_contents).hexdigest()}")


if __name__ == "__main__":
    main()
