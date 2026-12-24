# Qwen3.6-35B-A3B in FP4 on one RTX PRO 6000

Making [Qwen3.6-35B-A3B in NVFP4](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) faster on one RTX PRO 6000 Blackwell (SM120) in vLLM, with accuracy held against the BF16 model. Speed is measured on two workloads: chat-style benchmarks and a replay of recorded coding-agent sessions.

**Status:** the baseline is measured. Next: rank the bottlenecks and work on the biggest one.

## Results so far

Everything here ran on one RTX PRO 6000 Blackwell Server Edition at 600 W, unless noted, with vLLM pinned at `2af4a99` and no speculative decoding. The baseline is vLLM's default for this checkpoint: the Marlin kernels, which keep activations at 16 bits (W4A16). Each benchmark number is the median of 3 runs, with the lowest and highest in brackets.

### Chat

1,024 tokens of ShareGPT text in, 512 out.

| Requests at once | Marlin, output tokens/s | Marlin, ms per output token | `flashinfer_b12x`, tokens/s vs Marlin | `b12x`, tokens/s vs Marlin |
|---:|---:|---:|---:|---:|
| 1 | 271 (269–272) | 3.57 (3.57–3.62) | +5.4% | +9.5% |
| 4 | 770 (770–771) | 4.98 (4.98–4.98) | −4.6% | −0.7% |
| 8 | 1,161 (1,160–1,162) | 6.55 (6.53–6.56) | −11.6% | −6.5% |
| 16 | 1,698 (1,696–1,698) | 8.90 (8.90–8.91) | +0.5% | −5.6% |
| 64 | 3,066 (3,064–3,071) | 19.87 (19.84–20.01) | +3.4% | −5.4% |
| 256 | 4,659 (4,659–4,660) | 53.93 (53.92–53.94) | +4.6% | −1.8% |

Each backend is compared with a Marlin run on the same machine. `flashinfer_b12x` runs this checkpoint with 4-bit activations (W4A4). `b12x` is vLLM's own backend and keeps them at 16 bits.

### Coding agent

A replay of 30 recorded SWE-bench Lite sessions (1,426 model calls) with their original tool gaps. An agent step is one model call, from sending it to the last token.

| Sessions at once | Marlin, ms per agent step | Marlin, ms to first token on resume | `flashinfer_b12x`, ms per agent step |
|---:|---:|---:|---:|
| 1 | 587 (582–588) | 87 (85–89) | 572 (571–574) |
| 8 | 1,104 (1,102–1,106) | 104 (104–106) | 1,235 (1,232–1,241) |
| 16 | 1,764 (1,753–1,771) | 122 (120–122) | 1,735 (1,734–1,745) |

The prefix cache supplied 92.8% of the prompt tokens in every run. The two backends ran on different machines, so the 2–3% differences at 1 and 16 sessions may come from the machine. `b12x` hasn't been through the replay yet.

### Accuracy

Same vLLM commit and serve flags as the speed numbers.

| | BF16 model | Marlin (W4A16) | `flashinfer_b12x` (W4A4) | `b12x` (W4A16) |
|---|---:|---:|---:|---:|
| GSM8K, all 1,319 questions | 92.3% (91.9–92.3) | 91.2% (91.0–91.4) | 88.9% (88.6–89.9) | 91.1% (90.8–91.5) |
| KL from BF16 on WikiText-2, nats | – | 0.041 | 0.087 | 0.040 |
| KL from BF16 on the agent trace, nats | – | 0.014 | 0.028 | 0.014 |
| Agent format errors, strict | 27.7% (27.3–28.3) | 41.3% (39.6–42.0) | 33.7% (33.4–35.3) | 40.5% (39.7–41.6) |
| Agent format errors, relaxed | 2.6% (2.2–2.7) | 3.4% (3.3–4.5) | 5.8% (4.9–6.0) | 3.9% (3.0–4.0) |

KL is measured over the top 100 tokens, so it is a lower bound. GSM8K and KL for BF16, Marlin and `flashinfer_b12x` ran on a 450 W machine, which affects speed but not accuracy.

**What the two format-error rates mean.** The agent asks the model to put one shell command in a code block that starts with ```` ```mswea_bash_command ````. The word after the backticks is the block's tag. Models often write the more common ```` ```bash ```` instead.

- **Strict** is the agent's own rule: exactly one block with its tag, holding a command that parses. The agent rejects anything else, so this is how often a reply would really fail.
- **Relaxed** also accepts the `bash` tag. It shows how often the model failed to write one usable command under either tag. A misspelled tag still counts as an error.

With Marlin and `b12x`, most of the extra errors over BF16 are the choice of tag: Marlin's gap is 13.6 points under the strict rule and 0.8 under the relaxed one. `flashinfer_b12x` has fewer strict errors than Marlin but more relaxed ones, so it isn't simply better or worse at the format. Both rates are in `results/format_error_rates.csv`.

### Where the time goes

![Share of one decode step by part of the model, for chat at 1, 8 and 16 requests and agent sessions at 1 and 8](docs/images/step-breakdown.svg)

- **At 1 request, decode runs at 39% of the memory-bandwidth ceiling.** Reading the weights that one token needs takes at least 1.41 ms at the card's peak bandwidth, a ceiling of about 710 tokens/s. The step takes 3.58 ms. Of the 2.2 ms gap, about 1.1 ms is work that doesn't multiply by weights, and about 1.0 ms is weight layers running slower than a peak-speed read.
- **The routed experts grow the most with batch size,** from 13% of the step at 1 request to 38% at 16. Each token picks its own 8 of the 256 experts, so a bigger batch has more weights to read. Prefill suggests that reading is the limit and not the math: 1,024 tokens take only 4.4 times as long as 16 in the same layers. Hardware counters haven't confirmed this yet.
- **Agent sessions spend more time in attention.** Their prompts are much longer than the chat ones. At 8 at once, attention outside its projections takes 1.47 ms per step, against 0.37 ms in chat.
- **The GPU is almost never idle during decode:** 3% of the step at 1 request and about 1% at 8 and 16. A lone 1,024-token prefill is different. It takes 53 ms, and the GPU is busy for only about 28 ms of that.

| | Share of time in prefill | Measured from |
|---|---:|---|
| Chat, 1 request | 2.8% | the profile |
| Chat, 8 requests | 5.6% | the profile |
| Chat, 16 requests | 8.2% | the profile |
| Agent, 1 session | 7.6% at most | the full replay: time waiting for the first token, which includes some CPU time |
| Agent, 8 sessions | about 15% | an estimate: prefill times from the profile, applied to every call in the replay |

<details>
<summary>Every part of the decode step, in microseconds</summary>

| | Chat, 1 | Chat, 8 | Chat, 16 | Agent, 1 | Agent, 8 |
|---|---:|---:|---:|---:|---:|
| Routed experts: matmuls (FP4) | 481 | 2,087 | 3,351 | 484 | 1,761 |
| Routed experts: routing and bookkeeping | 277 | 305 | 308 | 279 | 314 |
| Shared expert (mostly FP4) | 672 | 1,057 | 1,697 | 665 | 1,076 |
| Gated DeltaNet: projections (mostly FP8) | 858 | 1,171 | 957 | 851 | 1,147 |
| Gated DeltaNet: the rest | 226 | 628 | 1,056 | 228 | 545 |
| Attention: projections (FP8) | 241 | 334 | 328 | 243 | 309 |
| Attention: the rest | 339 | 367 | 489 | 635 | 1,467 |
| `lm_head` (FP4) | 200 | 201 | 204 | 199 | 201 |
| Norms and residual adds | 130 | 160 | 168 | 131 | 160 |
| Sampling and step setup | 58 | 72 | 102 | 178 | 198 |
| GPU idle | 101 | 92 | 86 | 102 | 86 |
| **Whole step** | **3,584** | **6,474** | **8,747** | **3,996** | **7,263** |

These come from one Nsight Systems capture per column, of about 1,000 steps each. The median chat steps are within 1% of the benchmark's time per token, so profiling didn't noticeably slow them down. The shared and routed experts run at the same time on the GPU, so summed kernel times come to about 140% of the real step. Here, each moment is split evenly between the kernels running in it. `analysis/step_breakdown.py` does this.

</details>

### Problems hit

- **`flashinfer_b12x` returned garbage by default** at this vLLM commit, scoring 1.6% on GSM8K. It matches vLLM issue [#67914](https://github.com/vllm-project/vllm/issues/67914), and setting `VLLM_MOE_USE_DEEP_GEMM=0` avoids it.
- **FP4 replies are rejected by the agent more often than BF16 ones, mostly over the tag.** Most rejected replies hold a usable command in a ```` ```bash ```` block instead of the tag the agent asks for. If that tag is accepted, errors fall to 3.4–5.8% for the FP4 setups and 2.6% for BF16.
- **One rented machine had a faulty GPU.** CUDA wouldn't start, and the provider confirmed the hardware fault.
- **The same GPU comes with different power limits** on rented machines, 450 W or 600 W, so speeds are only compared at 600 W.
- **30 sessions can't keep 16 slots busy.** Each 16-session run replays the trace twice, with separate cache salts so the second copy can't reuse the first one's cache.
- **Most profiles after the first on a server came out empty,** so each agent profile gets its own server run.

## Run it yourself

These steps install the pinned vLLM, start the Marlin baseline and run the chat benchmark. They need an RTX PRO 6000 Blackwell, [uv](https://docs.astral.sh/uv/) and about 25 GB for the FP4 model.

```bash
uv venv --python 3.12 && . .venv/bin/activate
uv pip install vllm --constraint env/python-constraints.txt --torch-backend=cu132 --extra-index-url "https://wheels.vllm.ai/$(cat env/VLLM_COMMIT)"
vllm download-kernels
hf download nvidia/Qwen3.6-35B-A3B-NVFP4 --revision 1355db6a052410cfd62085d94b58866fd0f2c3c5 --local-dir /root/models/Qwen3.6-35B-A3B-NVFP4
. env/serve.env && vllm serve $FP4_MARLIN_SERVER_FLAGS
```

In a second shell, with the same environment active:

```bash
uv run scripts/build_chat_prompts.py
python3 scripts/bench_chat.py --label fp4-marlin --results-folder results/raw/my-first-run
```

The chat benchmark is the only one that runs from this repo alone. The agent replay and the format error test need the recorded agent sessions, which aren't included here. So does `build_accuracy_inputs.py`, which makes the inputs for KL and GSM8K.

The checks need no GPU. Run any `test_*.py` file with `python3`; the few that need the recorded sessions say they were skipped.

## What's here

| Path | What it is |
| --- | --- |
| `scripts/` | The harnesses: chat benchmark, agent replay and accuracy tests (KL, GSM8K, format errors) |
| `analysis/` | Turns Nsight Systems captures into the time breakdown and draws the chart |
| `env/` | The pinned vLLM commit and packages, and the settings for serving, benchmarks and profiling |
| `results/summary.csv` | Every speed result: median, lowest and highest of the 3 runs. Its `results_folder` column names raw run folders that aren't included here |
| `results/format_error_rates.csv` | Both format-error rates for each setup: median, lowest and highest of the 3 runs |
| `results/profiles/` | The time breakdown behind the chart, and each prefill step in the captures |
