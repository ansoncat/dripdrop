# Splash

[![CI](https://github.com/incoai/splash/actions/workflows/ci.yml/badge.svg)](https://github.com/incoai/splash/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#quick-start)

**A local inference engine for Apple silicon, built around the model.**

> **DripDrop is a fork of [incoai/splash](https://github.com/incoai/splash)**
> that adds models and features not (yet) upstream, under the same Apache-2.0
> license, modified by its maintainer. Below this box is upstream's README,
> with the DeepSeek-V4.1 paragraph from PR #619 under Models; the fork's own
> documentation is [docs/dripdrop.md](docs/dripdrop.md).
> 中文說明：[README.zh-TW.md](README.zh-TW.md).
>
> What the fork adds:
>
> - **NVIDIA Nemotron 3.5 Bolt (74B-A9B) and Super VL (120B-A12B)**, with
>   NVIDIA's LiLiCorr drafts, RADIO vision, SSD expert streaming and video
>   input ([Nemotron 3.5](docs/dripdrop.md#nemotron-35)).
> - **NVIDIA Nemotron 3.5 Lightning and Nemotron-Labs Cascade-3 (30B-A3B)**,
>   text alone. Their drafts aren't installed automatically: NVIDIA's NVFP4
>   DSpark draft for Lightning, which the installer converts to BF16, and
>   leventct's or latencylabs' DFlash2 draft for
>   Cascade-3 ([Lightning and Cascade-3](docs/dripdrop.md#nemotron-35-lightning-and-cascade-3)).
> - **DeepSeek-V4.1-Flash with its DSpark drafter**, from
>   [incoai/splash#619](https://github.com/incoai/splash/pull/619) by
>   Thomas Zenkel (not merged upstream), ported to 1.9.1 with fixes and an
>   opt-in CED prefill ([DeepSeek-V4.1](docs/dripdrop.md#deepseek-v41-flash)).
> - **A Qwen3.8-Flash-Next control vector**, not proposed upstream
>   ([control vector](docs/dripdrop.md#qwen38-flash-next-control-vector)).
>
> It also changes one upstream behavior: streamed experts are read ahead as in
> 1.8.2, not one at a time during decode
> ([read-ahead](docs/dripdrop.md#streamed-expert-read-ahead)). The Nemotron 3.5
> models and DeepSeek-V4.1 serve at most 8 requests at once; upstream's models,
> up to 64.
>
> **Measured on one M5 Pro** (20-core GPU, 64 GB) by the maintainer; not
> upstream's numbers. These tables weren't remeasured on 1.9.1-dripdrop.1; its
> [release notes](https://github.com/ansoncat/dripdrop/releases/tag/1.9.1-dripdrop.1)
> list what was measured for it. Decode speed in tokens per second (median of
> four runs, greedy, thinking off, no cached prompt tokens), and time to first
> token for the longest prompt; Bolt, Super and DeepSeek on 1.8.2-dripdrop.1,
> Lightning and Cascade-3 on 1.9.1-dripdrop.4:
>
> | Model | Weights; activations; KV | Code | English | Chinese | 2K code | 5K notes | 33K doc | 33K TTFT |
> | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
> | Bolt, resident | NVIDIA 24 GB GGUF; bf16; int8 | 123 | 74 | 60 | 114 | 73 | 69 | 30.5 s |
> | Super VL, experts streamed, 256K context | `UD-IQ3_XXS`; bf16; int8 | 47 | 35 | 31 | 42 | 31 | 32 | 46.3 s |
> | DeepSeek-V4.1-Flash-1214 + DSpark, streamed, CED off¹ | `UD-IQ1_S`; auto (int8 in prefill chunks over 64 rows); bf16 | 31 | 19 | 19 | 29 | 25 | 21 | 91.8 s |
> | Lightning + NVIDIA DSpark, resident³ | ggml-org `Q8_0`; bf16; int8 | 113 | 75 | 63 | 95 | 59 | 67 | 11.9 s |
> | Cascade-3 + latencylabs DFlash2, resident³ | bartowski `Q8_0`; bf16; int8 | 91 | 65 | 55 | 86 | 51 | 53 | 11.9 s |
>
> ¹ With DeepSeek's tokenizer the 5K and 33K prompts are about 4.7K and 28K
> tokens. In an earlier session, Bolt decoded code at 115–120 tokens per
> second against 45–46 for llama.cpp b11681 with its DFlash draft and Q8_0
> Mamba weights, 2.5–2.6× as fast
> ([Nemotron measurements](docs/dripdrop.md#nemotron-35-measurements)).
>
> ³ With the drafts named in the table, which you download and pass with
> `--draft-model` ([Lightning and Cascade-3](docs/dripdrop.md#nemotron-35-lightning-and-cascade-3)).
> Later in the same session, Lightning with `SPLASH_DSPARK_MARKOV_Q8=1` decoded
> 113, 79, 66, 97, 64 and 70 tokens per second on the six prompts in the
> table's order (medians of four runs per prompt, two in each of two arms);
> each prompt carries its own nonce, and how many tokens the draft gets
> accepted changes with it.
>
> Quality on the maintainer's eval suite, from earlier runs on
> 1.8.0-dripdrop.1; the Qwen rows ran on upstream Splash 1.8.0, for reference.
> Thinking on. LiveCodeBench and BFCL used temperature 1.0 and top-p 0.95,
> with effort requested as high. ShellBench and agentic coding ran through
> Claude Code with 900 s per task. Samples are small, so treat differences of a
> few questions with caution.
>
> | Model | LiveCodeBench v6 (80) | BFCL multi-turn miss-param (40) | BFCL irrelevance (60) | ShellBench (20) | Agentic coding, runs passed (5 tasks × 2) |
> | --- | ---: | ---: | ---: | ---: | ---: |
> | Bolt (NVIDIA 24 GB) | 62.5% | 47.5% | 78.3% | 20% | 5/10 |
> | Super VL `UD-IQ3_XXS` | 73.8% | 52.5% | 81.7% | 25% | 4/10 |
> | DeepSeek-V4.1-Flash-1214 `UD-IQ1_S` | **86.3%** | 37.5% | 68.3% | 15%² | 3/10 |
> | Qwen3.8-27B (oQ4e) | 67.5% | 47.5% | 78.3% | – | 6/10 |
> | Qwen4-35B-A3B (`UD-Q4_K_M`) | 57.5% | 50.0% | 71.7% | 35% | **8/10** |
>
> ² DeepSeek-V4.1-Flash-1214 timed out on 17 of 20 ShellBench tasks.
>
> On a separate Traditional Chinese test, simplified characters were 0.2% of
> all Han characters in Bolt's answers, 0.1% in Super's, 6.0% in
> DeepSeek-V4.1-1214's and 0.03% in DeepSeek-V4.1-1017's.
>
> | Branch | What it holds |
> | --- | --- |
> | `main` (default) | the fork, verified on real models; releases come from here |
> | `dev` | merges and development, ahead of `main` |
> | `splash-official` | upstream's `main`, unchanged |
> | `nemotron`, `ds41-pr619`, `nemotron-1.*` | frozen earlier lines and merges, kept for reference |
>
> The fork is developed and tested on a single M5 Pro (20-core GPU, 64 GB);
> see [test hardware and process](docs/dripdrop.md#test-hardware-and-process).
>
> The desktop app, Homebrew formula and CI badge below are upstream's and
> don't include these changes. Install the fork's prebuilt
> [1.9.1-dripdrop.4](https://github.com/ansoncat/dripdrop/releases/tag/1.9.1-dripdrop.4)
> (unsigned; Apple silicon, macOS 26.4 or later) as a `dripdrop` command,
> beside any Homebrew `splash` or earlier `splash-nemotron`:
>
> ```bash
> curl -fsSL https://github.com/ansoncat/dripdrop/releases/download/1.9.1-dripdrop.4/install.sh | sh
> dripdrop serve --model nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --activations bf16
> ```
>
> Or build it from source. It needs macOS 26.4 or later, Xcode 26 or newer
> with its Metal Toolchain, and Python 3.12–3.14
> ([build requirements](docs/README.md)):
>
> ```bash
> git clone https://github.com/ansoncat/dripdrop.git
> cd dripdrop
> make -j4
> ./splash serve --model nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --activations bf16
> ```
>
> A source build's command is still `./splash`; use it wherever upstream's
> docs say `splash`. If `make` reports a missing Metal Toolchain, install it
> with `xcodebuild -downloadComponent MetalToolchain`.

Splash runs coding agents and OpenAI or Anthropic compatible applications on
one Mac. It combines [DFlash 2](https://inco.ai/blog/dflash2/) speculative
decoding, specialized Metal kernels, and automatic memory planning, with
vision, tool calling, and a built-in chat page.
It reuses cached prefixes and batches concurrent requests automatically.
Splash runs coding agents and OpenAI- or Anthropic-compatible applications
on a single Mac. It combines [DFlash2](https://inco.ai/blog/dflash2/)
speculative decoding with specialized Metal kernels, continuous batching,
and automatic memory management.

Splash reuses cached prefixes across requests and conversations, even under
memory pressure.

## Quick start

[Download the Splash desktop app](https://github.com/incoai/splash/releases/latest/download/Splash.dmg)
for an Apple M3 or newer on macOS 26.4 or later, open the disk image and drag
Splash into Applications.

Install the CLI with [Homebrew](https://brew.sh) and start a model:

```bash
brew install incoai/tap/splash
splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
```

See recommended models for Macs with [16 GB](docs/performance.md#smaller-ggufs-on-16-gb-macs)
or [24 GB](docs/performance.md#smaller-ggufs-on-24-gb-macs) of memory.

The first run downloads the model and its matching draft. Later starts reuse
both. See [storage requirements](docs/server.md#model-storage).

Once it prints `Ready`, leave this terminal open. Open <http://127.0.0.1:8000>
in your browser, or run an installed coding agent from another terminal:

```bash
splash opencode    # or: splash claude / splash codex / splash hermes / splash pi
```

For a server started with another `--port`, pass the same `--port` to the agent.

Press Ctrl+C in the server terminal to stop Splash.
For LM Studio Bionic, follow its [Splash setup guide](https://lmstudio.ai/blog/splash-engine).

## Use the API

OpenAI Chat Completions, Responses and Completions, and Anthropic Messages,
with streaming, tool calls, JSON Schema output, and base64 images and PDFs:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]
  }'
```

Reasoning follows the model’s default. In Chat, use `"reasoning_effort": "none"`
to disable it on models with a thinking switch. Flint decides for itself, and
Inkling-2-Mini may still reason briefly. In Anthropic Messages, use `thinking`.

[Reasoning settings](docs/server.md#default-reasoning-effort) ·
[Tool calls](docs/api.md#tool-calls) ·
[API details](docs/api.md)

## Models

Splash automatically selects a matching DFlash2 draft for each model below.

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-27B | [`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/main) |
| Qwen3.6-35B-A3B | [`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/main) |
| Qwen3.5-122B-A10B (including Ornith-1.5-122B) | [`unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF/tree/main) | [`ornith-ai/Ornith-1.5-122B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-122B-MLX-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Flint | [`unsloth/flint-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/flint-GGUF/tree/main) | [`mlx-community/flint-mixed-3-4bit`](https://huggingface.co/mlx-community/flint-mixed-3-4bit/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |

Splash also serves DeepSeek-V4.1-Flash
(`ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF:IQ1_M`), which has no
DFlash2 draft, so it decodes without one unless `--draft-model` names its
own. Its IQ1_M build (120.7 GB) streams its routed experts from the SSD, and
its Engram tables, the last
part of its split GGUF that its variants share (110.6 GB), always stream;
it reads llama.cpp's layout of these files (b11870 and newer). A 48 GB Mac serves
it at 8–11 tokens per second. With `--draft-model
unsloth/DeepSeek-V4.1-Flash-1017-GGUF` (or a local `dspark-*.gguf`) it decodes
with its own block drafter DSpark (8 GB, which its experts then lack): on a
48 GB Mac about 20% faster on prose, more with memory to spare
([drafts](docs/models.md#drafts)).

Use `--model OWNER/REPO:VARIANT` to select a GGUF variant.

- **Weights** · Splash also supports compatible [AWQ, GPTQ, AutoRound and compressed-tensors](docs/models.md#integer-targets)
  checkpoints, [block-scaled FP8](docs/models.md#fine-grained-fp8-targets), MXFP4, MXFP8, NVFP4 and [BF16/F16](docs/models.md#16-bit-weights).
  Qwen4-35B-A3B also loads [oQh v2](docs/models.md#oqh-v2) checkpoints.
- **[LoRA](docs/models.md#lora-adapters)** · Add `--lora DIR` to apply a PEFT adapter without changing the base weights.
- **[Mac app](docs/package.md#desktop-app)** · Open **…** next to a model to choose a chat template or load a LoRA adapter
  or DFlash2 draft from disk or Hugging Face.

[All supported formats](docs/models.md#upstream-model-loading) ·
Models tested on [16 GB](docs/performance.md#smaller-ggufs-on-16-gb-macs) and
[24 GB Macs](docs/performance.md#smaller-ggufs-on-24-gb-macs)

To serve local files offline, point Splash at a GGUF file or model directory:

```bash
splash serve --model local/qwen \
  --model-dir /models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --draft-model /models/Qwen3.8-27B-DFlash2
```

This prepares local files without contacting the Hub; `--model` is the name
reported by the API. Omit `--draft-model` to use the family's draft from the
Hub cache, or add `--mmproj /models/mmproj-BF16.gguf` for a GGUF's vision.
See [local model files](docs/models.md#local-model-files) for details.

## Settings

Splash sizes memory and context automatically. Qwen4 and Muse Glimmer support
up to 1,048,576 tokens when memory permits. To override a setting, pass it to
`splash serve`.

| Option | Purpose |
| --- | --- |
| `--max-memory 28G` | Cap Metal memory use. |
| `--idle-release off` | Keep the model loaded while idle (default timeout: 10m). |
| `--max-context 100K` | Set the context limit. |
| `--max-concurrent-requests 16` | Answer up to 16 requests at once. Default: 4, at most 64. |
| `--language-only` | Skip vision and serve text only. |
| `--kv-format` | INT8 (default), BF16, or [4-bit](docs/server.md#kv-cache-precision). |
| `--state-format bf16` | Use BF16 recurrent states, half the size. Default: FP32. |
| `--cached-states exact` | Cache recurrent states unquantized. Default: INT8. |
| `--activations bf16` | Use BF16 activations. |
| `--disable-ane` | Prefill on the GPU alone. |
| `--max-cache-disk 16G` | Cap the SSD cache (auto: up to 32 GiB). Use `0` to disable. |
| `--persistent-cache` | Keep the SSD cache across restarts. Off by default. |

On M5 and later Macs, Splash reads prompts with
[INT8 activations](docs/server.md#activation-precision) where the weights allow
it, except on Inkling-2-Mini. Eligible models use the Neural Engine for prefill
when faster.

The server listens on localhost without authentication by default. For LAN
access, authentication, browser apps on other origins, and other options, see
[server configuration](docs/server.md#server-configuration) or
`splash serve --help`.
[Concurrent requests](docs/server.md#many-requests-at-once) ·
[KV precision](docs/server.md#kv-cache-precision) ·
[SSD cache](docs/server.md#ssd-cache) ·
[Advanced memory settings](docs/server.md#memory-and-context)

## Performance

Selected SPEED-Bench coding prompts over HTTP on M5 Pro:

- **Splash 1.0** measured the 35B and 27B on a 16-core GPU with 48 GB. Ratios are against the next-fastest engine in the launch benchmark.
- **Splash 1.4.0** measured Flash-Next Q2_0 on a 20-core GPU with 64 GB. Ratios are against Strata serving the same GGUF.

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B | Qwen3.8-Flash-Next |
| --- | ---: | ---: | ---: |
| Decode · short prompt | 210 tok/s (1.7×) | 74 tok/s (2.0×) | 95 tok/s (1.3×) |
| Prefill · 32K prompt | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) | 1,312 tok/s (1.3×) |
| Cached time to first token · 32K replay | 123 ms (6.6×) | 282 ms (7.3×) | 171 ms (212×) |
| Aggregate decode · 4 concurrent short prompts | 357 tok/s (2.0×) | 170 tok/s (3.9×) | 171 tok/s (2.4×) |

[Launch benchmarks](https://inco.ai/blog/splash/) ·
[Flash-Next benchmark](https://github.com/incoai/splash/releases/tag/1.4.0) ·
[Run benchmarks locally](docs/validate.md#local-benchmarks) ·
[Compare engines on your Mac](docs/validate.md#speed-against-other-engines)

### GGUF against llama.cpp

Same Unsloth UD-Q4_K_M weights on Metal. Decode speed in tok/s:

| Model | Engine | M5 Pro, 20-core GPU | M3 Max, 40-core GPU |
| --- | --- | ---: | ---: |
| 27B | llama.cpp | 16 | 17 |
| | llama.cpp with MTP | 27 | 20 |
| | **Splash** | **74** | **92** |
| 35B-A3B | llama.cpp | 69 | 66 |
| | **Splash** | **175** | **209** |

That is **2.5–3.2×** as fast on the 35B and **4.5–5.3×** on the 27B
(**2.7–4.6×** against MTP).

**Closely matches llama.cpp's predictions.**

| Next-token agreement ↑ | 27B | 35B-A3B |
| --- | ---: | ---: |
| llama.cpp: CPU vs. GPU | 97.8% | 96.5–96.9% |
| llama.cpp: single-token vs. batched | 99.65–99.75% | 97.95% |
| **Splash vs. llama.cpp** | **99.30–99.45%** | **97.83–98.14%** |

The next-token comparison used BF16 KV and `--disable-ane`.
[Benchmark details](docs/performance.md#gguf-against-llamacpp)

## Design

Each supported model pairs a trained DFlash2 draft with Metal kernels for its
shapes. The runtime, scheduler, cache, and API are shared. Weights are
converted to the kernels' layouts as they load, with no copy on disk; kernels
ship precompiled, with no Xcode or local tuning required.
[How Splash works](https://inco.ai/blog/splash/)

## More

- [What’s new in Splash 1.9.2](docs/release-notes/1.9.2.md)
- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Issues and feedback](https://github.com/incoai/splash/issues)
- [Apache-2.0](LICENSE). GGUF kernels include MIT-licensed material from
  llama.cpp; see [third-party notices](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
