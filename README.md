# Splash

[![CI](https://github.com/incoai/splash/actions/workflows/ci.yml/badge.svg)](https://github.com/incoai/splash/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#quick-start)

**A local inference engine for Apple silicon, built around the model.**

> **DripDrop is a fork of [incoai/splash](https://github.com/incoai/splash)**
> that adds models and features not (yet) upstream, under the same Apache-2.0
> license, modified by its maintainer. Below this box is upstream's README;
> its DeepSeek-V4.1 paragraph under Models is from PR #619. The fork's own
> documentation, with commands, limits, switches and measurements, is
> [docs/dripdrop.md](docs/dripdrop.md). 中文說明：[README.zh-TW.md](README.zh-TW.md).
>
> What the fork adds:
>
> - **NVIDIA Nemotron 3.5 Bolt (74B-A9B) and Super VL (120B-A12B)**, with
>   NVIDIA's LiLiCorr drafts, RADIO vision, SSD expert streaming and video
>   input ([Nemotron 3.5](docs/dripdrop.md#nemotron-35)).
> - **NVIDIA Nemotron 3.5 Lightning and Nemotron-Labs Cascade-3 (30B-A3B)**,
>   text alone, with drafts you download
>   ([Lightning and Cascade-3](docs/dripdrop.md#nemotron-35-lightning-and-cascade-3)).
> - **DeepSeek-V4.1-Flash with its DSpark drafter**, from
>   [incoai/splash#619](https://github.com/incoai/splash/pull/619) by
>   Thomas Zenkel (not merged upstream), ported to 1.9.3 with fixes and an
>   opt-in CED prefill ([DeepSeek-V4.1](docs/dripdrop.md#deepseek-v41-flash)).
> - **Mistral 5 Flash (NemoChonk-Flash-422B-A24B)**, its experts streamed from
>   the SSD, with optional multi-token prediction from the GGUF's nextn block
>   ([Mistral 5 Flash](docs/dripdrop.md#mistral-5-flash)).
> - **A Qwen3.8-Flash-Next control vector**, not proposed upstream
>   ([control vector](docs/dripdrop.md#qwen38-flash-next-control-vector)).
>
> It also changes two upstream behaviors: streamed experts are read ahead as
> in 1.8.2, and the Nemotron 3.5 models and DeepSeek-V4.1 serve at most 8
> requests at once, not upstream's 64, whatever the Settings below say
> ([changes to upstream](docs/dripdrop.md#changes-to-upstream-behavior)).
> The Nemotron models also refuse `--state-format bf16`.
>
> **Measured on one M5 Pro** (20-core GPU, 64 GB) by the maintainer; not
> upstream's numbers. Decode speed in tokens per second on 1.9.3-dripdrop.2
> (median of four runs, greedy, thinking off except for Flash, no cached prompt tokens), and time to first token for
> the longest prompt; precisions, footnotes and quality scores are in
> [measurements](docs/dripdrop.md#measurements):
>
> | Model | Code | English | Chinese | 2K code | 5K notes | 33K doc | 33K TTFT |
> | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
> | Bolt `UD-IQ3_XXS`, resident | 132 | 79 | 59 | 145 | 72 | 69 | 24.3 s |
> | Super VL `UD-IQ3_XXS`, streamed | 53 | 39 | 33 | 49 | 37 | 38 | 42.6 s |
> | DeepSeek-V4.1-Flash-1214 + DSpark, streamed | 28 | 19 | 19 | 26 | 25 | 20 | 84.5 s |
> | Lightning + NVIDIA DSpark | 121 | 83 | 68 | 105 | 70 | 73 | 11.0 s |
> | Cascade-3 + latencylabs DFlash2 | 98 | 68 | 61 | 96 | 65 | 59 | 10.8 s |
> | Mistral 5 Flash, streamed, MTP 1, thinking on¹ | 21 | 21 | 21 | 21 | 18 | 18 | 55.6 s |
>
> ¹ Its thinking can't be turned off; its counts include thinking tokens, and
> its time to first token is to the first thinking token.
>
> Upstream's desktop app, Homebrew formula and CI badge below don't include
> these changes. Install the fork's prebuilt
> [1.9.3-dripdrop.2](https://github.com/ansoncat/dripdrop/releases/tag/1.9.3-dripdrop.2)
> (unsigned; Apple silicon, macOS 26.4 or later) as a `dripdrop` command, or
> [build it from source](docs/dripdrop.md#install-and-build):
>
> ```bash
> curl -fsSL https://github.com/ansoncat/dripdrop/releases/download/1.9.3-dripdrop.2/install.sh | sh
> dripdrop serve --model nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --activations bf16
> ```
>
> The fork is developed and tested on that one Mac
> ([test hardware and process](docs/dripdrop.md#test-hardware-and-process),
> [branches](docs/dripdrop.md#branches-and-upstream-releases)).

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
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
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
    "model": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]
  }'
```

Reasoning follows the model’s default. In Chat, use `"reasoning_effort": "none"`
to disable it on models with a thinking switch. Flint decides for itself,
Inkling-2-Mini may still reason briefly, and Muse Glimmer and Mistral 5 Nano always
reason. In Anthropic Messages, use `thinking`.

[Reasoning settings](docs/server.md#default-reasoning-effort) ·
[Tool calls](docs/api.md#tool-calls) ·
[API details](docs/api.md)

## Models

Splash automatically selects a matching DFlash2 draft for each model below.

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/main) |
| Mistral-5-Nano | [`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/main) | [`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp/tree/main) |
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

[More models](docs/models.md#more-models): Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B and Flint.

Use `--model OWNER/REPO:VARIANT` to select a GGUF variant. `splash list` shows the
installed models, and `splash remove MODEL` deletes one. For Mistral 5 Nano on a Mac with less
than 48 GB, see [its smaller file](docs/models.md#mistral-5-nano).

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
splash serve --model local/qwen4 \
  --model-dir /models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M \
  --draft-model /models/Qwen4-35B-A3B-DFlash2
```

This prepares local files without contacting the Hub; `--model` is the name
reported by the API. Omit `--draft-model` to use the family's draft from the
Hub cache, or add `--mmproj /models/mmproj-BF16.gguf` for a GGUF's vision.
See [local model files](docs/models.md#local-model-files) for details.

## Settings

Splash sizes memory and context automatically. Qwen4, Muse Glimmer and Mistral 5
Nano support up to 1,048,576 tokens when memory permits. To override a setting, pass it to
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
| `--persistent-cache` | Keep the SSD cache across restarts, encrypted. Off by default. |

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

- [What’s new in Splash 1.9.3](docs/release-notes/1.9.3.md)
- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Issues and feedback](https://github.com/incoai/splash/issues)
- [Apache-2.0](LICENSE). GGUF kernels include MIT-licensed material from
  llama.cpp; see [third-party notices](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
