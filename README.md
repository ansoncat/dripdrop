# Splash

[![CI](https://github.com/incoai/splash/actions/workflows/ci.yml/badge.svg)](https://github.com/incoai/splash/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#quick-start)

**A local inference engine for Apple silicon, built around the model.**

> **This is a fork of [incoai/splash](https://github.com/incoai/splash).** It adds
> NVIDIA Nemotron 3.5 Bolt (74B-A9B) and Nemotron 3.5 Super VL (120B-A12B), with
> NVIDIA's LiLiCorr drafts, RADIO vision, and SSD expert streaming for both
> ([Nemotron 3.5](#nemotron-35-this-fork)), and video input for both.
> It can also project a control vector out of Qwen3.8-Flash-Next
> ([control vector](#qwen38-flash-next-control-vector-this-fork)).
> Everything else is upstream. 中文說明：[README.zh-TW.md](README.zh-TW.md).
>
> - `nemotron` (this default branch): all of the fork's changes, merged with
>   upstream's 1.7.5.
> - `nemotron-1.7.5`: that merge as its own branch; `nemotron-1.7.4`,
>   `nemotron-1.7.3`, `nemotron-1.7.2`, `nemotron-1.7`, `nemotron-1.6.1` and
>   `nemotron-1.6` are the earlier merges with 1.7.4, 1.7.3, 1.7.2, 1.7.0,
>   1.6.1 and 1.6.0.
> - `main`: tracks upstream unchanged.
> - Other branches each stack on the one before, on upstream's `main` of
>   October 31 (after 1.5.0), for changes that may be proposed upstream:
>   - `nemotron-3.5-bolt`: Bolt with its LiLiCorr draft and RADIO vision, as
>     proposed in [incoai/splash#633](https://github.com/incoai/splash/issues/633).
>   - `bolt-streaming`: streams Nemotron-H's routed experts from the SSD.
>   - `bench-tight-memory`: `backend-benchmark` warm-up under a tight `--max-memory`.
>   - `super-vl`: Nemotron 3.5 Super VL, and NVFP464 for its official NVFP4 GGUF.
>   - `nemotron-video`: video input with NVIDIA's EVS pruning.
>   - The Flash-Next control vector is only on `nemotron`; it isn't meant for
>     upstream.
>
> The desktop app and Homebrew formula below are upstream's and don't include
> these changes. Install the fork's prebuilt
> [1.7.5-nemotron.1](https://github.com/ansoncat/splash-nemotron/releases/tag/1.7.5-nemotron.1)
> (unsigned; Apple silicon, macOS 26.4 or later) as a `splash-nemotron`
> command, beside any Homebrew `splash`:
>
> ```bash
> curl -fsSL https://github.com/ansoncat/splash-nemotron/releases/download/1.7.5-nemotron.1/install.sh | sh
> splash-nemotron serve --model nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --activations bf16
> ```
>
> Or build this branch from source. It needs macOS 26.4 or
> later, Xcode 26 or newer with its Metal Toolchain, and Python 3.12–3.14
> ([build requirements](docs/README.md)):
>
> ```bash
> git clone -b nemotron https://github.com/ansoncat/splash-nemotron.git
> cd splash-nemotron
> make -j4
> ./splash serve --model nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --activations bf16
> ```
>
> The first serve sets up Python dependencies and downloads the model and its
> draft. Run `./splash` from this checkout wherever upstream's docs say `splash`.
> If `make` reports a missing Metal Toolchain, install it with
> `xcodebuild -downloadComponent MetalToolchain`.

Splash runs coding agents and OpenAI or Anthropic compatible applications on
one Mac. It combines [DFlash 2](https://inco.ai/blog/dflash2/) speculative
decoding, specialized Metal kernels, and automatic memory planning, with
vision, tool calling, and a built-in chat page.
It reuses cached prefixes and batches concurrent requests automatically.

## Quick start

[Download the Splash desktop app](https://github.com/incoai/splash/releases/latest/download/Splash.dmg)
for an Apple M3 or newer on macOS 26.4 or later, open the disk image and drag
Splash into Applications.

The command line needs the same Mac and [Homebrew](https://brew.sh):

```bash
brew install incoai/tap/splash
splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
```

The first run downloads the model and its matching draft and starts serving
on `127.0.0.1:8000`. Later starts reuse the downloads; leave room on disk for
them ([storage requirements](docs/server.md#model-storage)).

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

Reasoning follows the model default; `"reasoning_effort": "none"` turns it off
in Chat. Anthropic Messages requests ask for reasoning with `thinking`.
Flint and Inkling-2-Mini decide for themselves whether to reason: Inkling-2-Mini
still reasons briefly when asked for none.
[Reasoning settings](docs/server.md#default-reasoning-effort) ·
[Tool calls](docs/api.md#tool-calls) ·
[API details](docs/api.md)

## Models

Splash supports these model families, with a matching DFlash2 draft selected
automatically:

| Model | GGUF example | MLX 4-bit |
| --- | --- | --- |
| Qwen4-35B-A3B | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | `mlx-community/Qwen4-35B-A3B-4bit` |
| Qwen3.8-27B | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` | `mlx-community/Qwen3.8-27B-4bit` |
| Qwen3.6-35B-A3B | `unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M` | `mlx-community/Qwen3.6-35B-A3B-4bit` |
| Ornith-1.5-122B | `unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL` | `ornith-ai/Ornith-1.5-122B-MLX-4bit` |
| Qwen3.8-Flash-Next | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0` | `mlx-community/Qwen3.8-Flash-Next-4bit` |
| Flint | `unsloth/flint-GGUF:UD-Q4_K_XL` | `mlx-community/flint-mixed-3-4bit` |
| Inkling-2-Mini | `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M` | `mlx-community/Inkling-2-Mini-4bit` |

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

Unsloth GGUF variants span **1–8 bits**, including mixed-precision UD formats
up to `UD-Q8_K_XL`, whose BF16 tensors load too. Whole-BF16 and F16 models are
not supported: the installer refuses a GGUF whose projections and experts are
all BF16, F16 or F32.
[Prism ML Ternary Bonsai 2](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)
and [2.5](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) are also
supported in PQ2_0 (7.2 GB), including vision. Inkling-2-Mini also loads
from its release, `thinkingmachines/Inkling-2-Mini`. Pass
`OWNER/REPO:VARIANT` to `--model`, as in the quick start. MLX targets can be
affine 2–8-bit, including mixed precision, mxfp4, mxfp8 or nvfp4. NVIDIA's and
unsloth's NVFP4 checkpoints and NVFP4 GGUFs also load. Smaller Qwen3.8-27B,
Qwen3.6-35B-A3B and Inkling-2-Mini variants, and Qwen4-35B-A3B UD-Q4_K_M, run on
[24 GB Macs](docs/performance.md#smaller-ggufs-on-24-gb-macs).
[27B variants](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) ·
[35B variants](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) ·
[Ornith-1.5-122B variants](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF/tree/main) ·
[Flash-Next variants](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main) ·
[Qwen4-35B-A3B variants](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) ·
[Inkling-2-Mini variants](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main)

Qwen4-35B-A3B uses [RadixArk's draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
Vision and the tokenizer come from the target model's source.
[Model loading and compatibility](docs/models.md#upstream-model-loading) ·
[Supported formats](docs/models.md#gguf-targets)

To serve files already on this Mac, pass the target's GGUF file or GGUF/MLX
directory directly, and a compatible local DFlash2 draft:

```bash
splash serve --model local/qwen \
  --model-dir /models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --draft-model /models/Qwen3.8-27B-DFlash2
```

This prepares local files without contacting the Hub; `--model` is the name
reported by the API. Omit `--draft-model` to use the family's draft from the
Hub cache, or add `--mmproj /models/mmproj-BF16.gguf` for a GGUF's vision.
See [local model files](docs/models.md#local-model-files) for details.

### Nemotron 3.5 (this fork)

Bolt's draft is NVIDIA's `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF`,
picked automatically. NVIDIA ships it only as a GGUF, so the installer converts
it once into a BF16 DFlash2 checkpoint.

```bash
./splash serve --model nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --activations bf16
```

Super has no automatic draft. Download the target, ggml-org's LiLiCorr draft
and unsloth's mmproj with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
(about 54 GB), then serve them as local files:

```bash
hf download unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF \
  --include 'UD-IQ2_XXS/*' --include mmproj-BF16.gguf --local-dir ~/models/super
hf download ggml-org/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF \
  lilicorr-NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.gguf --local-dir ~/models/super/lilicorr
./splash serve --model local/Super \
  --model-dir ~/models/super/UD-IQ2_XXS/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-UD-IQ2_XXS-00001-of-00003.gguf \
  --draft-model ~/models/super/lilicorr --mmproj ~/models/super/mmproj-BF16.gguf \
  --activations bf16
```

The first serve prepares these files, converting the draft once; later starts
reuse it.

- Serve Bolt and Super with `--activations bf16`. Since upstream 1.7.2, M5 and
  newer Macs run Q8_0 prefill with int8 activations by default. On our 64 GB
  M5 Pro, Bolt decoded about 4% slower (fewer draft tokens accepted) and its
  prefill didn't get faster, and Super's automatic context with resident
  experts dropped from 205K to 197K tokens.
- When the experts don't fit, `--expert-memory auto` streams the routed experts
  from the SSD, as for the other MoE families.
- Super's native window is 1,048,576 tokens; Splash serves it up to 1,010,000,
  the most `--max-context` takes, which is also its `auto` ceiling.
- Super's official NVFP4 GGUF loads too: its routed down projection has
  2,688-wide rows, which load as NVFP464
  ([formats](docs/models.md#gguf-targets)).
- Both models take video: a `video_url` or `input_video` part with a base64 MP4
  or QuickTime data URL. Splash samples 1 frame per second, up to 128 frames
  (`--video-fps`, `--video-max-frames`), and lays the frames out as NVIDIA's
  processor does, two to a temporal patch, each pair labelled with its
  timestamps. Like the processor, it prunes 70% of the video's tokens by
  default (EVS, `--video-pruning`; `0` keeps them all), so a 2-minute video at
  1 FPS costs about 6.2K tokens instead of 16.8K. Prompt token counts match the
  processor's. Only the GOPs holding sampled frames are decoded: a
  30–60-minute video took about 20 s here. A video may be up to 256 MiB and take up
  to 120 s to decode; its base64 exceeds the default request size above about
  96 MiB, so serve long videos with `--max-request-size 1G`.

Limits outside this fork:

- Use ggml-org's Super LiLiCorr, not unsloth's: unsloth's doesn't match the
  official config (2 KV heads, no window, YaRN).
- Expert streaming was measured on a 64 GB Mac under `--max-memory`, not yet on
  a 32 GB one.

Not done yet:

- The Mamba-2 state is fp32 only; `--state-format bf16` is refused. A BF16 state
  needs its own kernels and a check of its error over long conversations.
- Video frames are decoded in software (the hardware decoder stalls while
  Super holds most of memory), the track's rotation is ignored, and WebM is
  refused. Neither model has an audio encoder.
- The kernels cover these two models' shapes only, as for every family; other
  Nemotron-H geometries are refused until they get their own variants.
- Super's draft states its own window of 8,192 tokens; it sees the engine's
  2,048-token draft context, a compile-time size of every draft kernel. Its
  acceptance at 33K tokens matches short prompts', so the window stays until a
  prompt shows a drop. Its other two settings make no difference: its output
  head is the target's rounded to NVFP4, and its ε of 1e-5 against the
  kernels' 1e-6 changes its norms by under one part in a million.

### Qwen3.8-Flash-Next control vector (this fork)

`--control-vector` takes a llama.cpp control-vector GGUF and projects its
directions out of Flash-Next's residual streams, `h -= (h·d)d` after each
layer, in prefill and verify alike. `--control-vector-layers FIRST-LAST`
limits it to those layers; direction N applies after layer N, as in llama.cpp.

```bash
./splash serve --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0 \
  --control-vector ~/models/cvec/china-v1.gguf --control-vector-layers 4-44
```

- Every request is projected; send `"control_vector": false` to leave it out
  for one request ([API](docs/api.md#control-vector)). Projected and plain
  requests batch together and keep separate prefix caches.
- Other models refuse the option at startup.
- With `china-v1.gguf` from `zjj1993/Qwen3.8-Flash-Next-uncensored-china`
  on layers 4–44, measured here (Q2_0, same session, greedy): answers to
  24 direct political questions stopped stating the official line (6 → 0)
  and stopped refusing June 4th; HumanEval+ and BFCL simple and multiple
  didn't drop, and BFCL parallel went from 38% to 52%. Names and framing
  inside ordinary tasks didn't change.

## Settings

Memory and context are sized automatically, up to the model's native context
window. To set your own limits or cache options, add these to `splash serve`:

| Option | Purpose |
| --- | --- |
| `--max-memory 28G` | Cap Metal memory use. |
| `--idle-release off` | Keep the model in memory while idle (default: release after 10m). |
| `--max-context 100K` | Set the context limit. Up to `1M` tokens. |
| `--language-only` | Skip vision; serve text only. |
| `--kv-format bf16` | Use BF16 KV cache. Default: 8-bit (INT8). |
| `--state-format bf16` | Use BF16 recurrent states, half the size. Default: FP32. |
| `--cached-states exact` | Cache recurrent states unquantized. Default: 8-bit (INT8). |
| `--activations bf16` | Use BF16 activations. Default: auto. |
| `--disable-ane` | Prefill on the GPU alone. Default: the 27B also uses the Neural Engine. |
| `--max-cache-disk 16G` | Cap the SSD cache (default: auto, up to 32 GiB; `0` turns it off). |
| `--persistent-cache` | Keep the SSD cache across restarts. Off by default. |

Use `--max-memory` to leave room for other applications.
The server listens on localhost without authentication by default. For LAN
access, authentication, browser apps on other origins, and other options, see
[server configuration](docs/server.md#server-configuration) or
`splash serve --help`.
[KV precision](docs/server.md#kv-cache-precision) ·
[SSD cache](docs/server.md#ssd-cache) ·
[Advanced memory settings](docs/server.md#memory-and-context)

## Performance

Measured with Splash 1.0 on an M5 Pro (16-core GPU, 48 GB), using its model
packages and selected SPEED-Bench coding prompts over HTTP. Ratios compare
with the next-fastest engine measured in that benchmark. Qwen3.8-Flash-Next
(`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`) was measured the same way
with this release on an M5 Pro (20-core GPU, 64 GB); its ratios compare with
Strata serving the same GGUF on that Mac.

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B | Qwen3.8-Flash-Next |
| --- | ---: | ---: | ---: |
| Decode · short prompt | 210 tok/s (1.7×) | 74 tok/s (2.0×) | 95 tok/s (1.3×) |
| Prefill · 32K prompt | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) | 1,312 tok/s (1.3×) |
| Cached time to first token · 32K replay | 123 ms (6.6×) | 282 ms (7.3×) | 171 ms (212×) |
| Aggregate decode · 4 concurrent short prompts | 357 tok/s (2.0×) | 170 tok/s (3.9×) | 171 tok/s (2.4×) |

[Launch benchmarks](https://inco.ai/blog/splash/) ·
[Measurement details](docs/performance.md#splash-10-launch-benchmarks) ·
[Run benchmarks locally](docs/validate.md#local-benchmarks)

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

Splash uses BF16 KV and `--disable-ane` in this comparison.
[Benchmark details](docs/performance.md#gguf-against-llamacpp)

### Nemotron 3.5 on this fork

Measured by the fork's maintainer on an M5 Pro (20-core GPU, 64 GB): greedy,
thinking off, prefix cache off, runs of each engine interleaved in one session.
These are not upstream's numbers.

Bolt against llama.cpp (b11681 with its DFlash draft), decode speed in tok/s:

| Prompt | llama.cpp | **Splash** | Ratio |
| --- | ---: | ---: | ---: |
| Code | 45–46 | **115–120** | 2.5–2.6× |
| English prose | 34–40 | **62–68** | 1.6–2.0× |
| Traditional Chinese prose | 30–32 | **49–55** | 1.6–1.9× |
| 33K-token document, explained | 30 | **61** | 2.1× |

Time to first token is 1.6× as fast at 2K, 5K and 33K tokens. llama.cpp runs a
copy of the official GGUF with the Mamba tensors in Q8_0, since its Metal
backend doesn't run them in NVFP4; Splash runs the official GGUF.

> **Streamed experts before 1.7.4-nemotron.1**: chunks of a streamed prefill
> group shared one latent buffer, so on Bolt and Super a prompt prefilled in
> groups of two or more 2,048-token chunks was prefilled wrong. Resident runs
> weren't affected. 1.7.4-nemotron.1 fixes this. On streamed Super
> `UD-IQ3_XXS`, the fix took agentic coding through Claude Code from 0 to 8 of
> 9 runs passed, and answers on a ~33K-token document from 24 to 36 of 36.
> For the streamed figures below (Bolt at `20G` and `38G`, Super `UD-IQ3_XXS`):
> - Prefill speed and the time of each decode step don't depend on the bug.
> - Decode speed on prompts over 2,048 tokens does, through what the model
>   writes and so how many draft tokens it accepts. After the fix, Super's
>   decode on such prompts measured 0.80–0.97× the earlier figures (the 32K
>   figure `40.5` was measured before the fix). Shorter prompts measured
>   0.95–1.04×.
> - The HumanEval+, BFCL and Traditional Chinese results come mostly from
>   prompts under 2,048 tokens and probably weren't affected, but haven't been
>   rerun.
>
> The Super NVFP4 row was measured after the fix.

- **Bolt with streamed experts**, `--max-memory 20G`: about 0.7× the resident
  decode speed, with logits bit-identical to resident on an early build (80 prefixes). This was simulated on the
  64 GB Mac and hasn't been run on a 32 GB one.
- **Memory optimizations (1.7.3-nemotron.2)**: fixed Nemotron-H latent MoE
  prefill scratch sizing, aliased Mamba-2/MoE prefill scratch (−1.28 GiB on
  Super, −438 MiB on Bolt), deferred RADIO vision weight loading until the first
  image or video (−1.57 GiB), and capped streamed expert staging at 320 MiB
  (Super staging 1,296 → 319 MiB; Bolt widest layer 387 → 320 MiB; Super NVFP4 keeps 410 MiB so a long prefill chunk takes at most 8 load rounds per layer and stays within Metal’s 512 command buffers). On 64 GB,
  Super `UD-IQ2_XXS` now stays 100% resident at 256K context (~46.9 GiB actual),
  and Super `UD-IQ3_XXS` streams at 80–82% residency (95.5% decode hit rate) at
  full 256K context with 0.85× `UD-IQ2_XXS` decode speed (up from 0.56–0.70× on
  1.5).

| Model | GGUF | Experts on 64 GB (256K) | Decode |
| --- | --- | --- | --- |
| Bolt | NVIDIA NVFP4 (24 GB) | resident (~25.0 GiB actual) | baseline |
| Bolt | unsloth UD-IQ2_XXS | resident | 0.94–1.19× |
| Bolt | unsloth UD-Q4_K_XL (46.7 GiB) | resident (or 95% with `--expert-memory 38G`) | 0.82× (1.01× at `38G`) |
| Super VL | unsloth UD-IQ2_XXS (47.6 GiB) | resident (~46.9 GiB actual) | baseline (0.54–0.75× Bolt) |
| Super VL | unsloth UD-IQ3_XXS (55.7 GiB) | 80–82% resident, streamed (~47.3 GiB actual) | 0.85× (34–57 tok/s; 32k 40.5) |
| Super VL | ggml-org NVFP4 (71.6 GiB) | 52% resident, streamed (83% decode hit rate) | 0.36–0.50× streamed `UD-IQ3_XXS` (13–22 tok/s; 1.7.4-nemotron.1, after the fix) |

On HumanEval+, BFCL and a Traditional Chinese check, Super's `UD-IQ2_XXS` and
`UD-IQ3_XXS` showed no statistically significant difference (Super's NVFP4
wasn't measured). Bolt's `UD-Q4_K_XL` improved BFCL multiple over NVIDIA's NVFP4
(96% vs 91%, p = 0.021), but leaked more Simplified Chinese (5.43% vs 2.31%) and
trailed Super `UD-IQ3_XXS` on BFCL parallel (69% vs 81%, p = 0.0022) at the same
~53.5 GiB wired footprint. The maintainer runs Bolt's NVFP4 and Super's
`UD-IQ3_XXS`.

#### Choosing a quantization (December 2026)

NVIDIA's 24 GB Bolt GGUF, called NVFP4 above, isn't NVFP4 throughout: its
routed and shared experts are IQ2_XXS (2.06 bits per weight), recovered with
quantization-aware distillation (QAD) from the BF16 model. Only the Mamba layers
are NVFP4, and the embedding and output Q8_0. Decode reads every active
expert's bytes, so it decodes faster than unsloth's larger quantizations.

KL against unsloth's Q8_0 (experts streamed), teacher-forced on the 2,011
assistant positions of three agentic shell conversations of 12,288 tokens in
Bolt's chat template, on 1.7.5-nemotron.1 with BF16 activations and KV. Decode
and wired memory come from a separate interleaved run with the default int8 KV,
the median of nine prompts against the official GGUF:

| Bolt GGUF | Size | KL mean | Top-1 | NLL (Q8_0: 1.4109) | Decode | Wired |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA 24 GB | 22.0 GB | 0.065 | 89.7% | 1.4816 | 1.00× | 25.9 GiB |
| unsloth UD-IQ2_XXS | 22.0 GB | 0.0525 | 91.0% | 1.4523 | | |
| unsloth UD-IQ2_M | 24.6 GB | 0.042 | 91.6% | 1.4321 | | |
| unsloth UD-Q2_K_XL | 28.8 GB | 0.026 | 94.4% | 1.4128 | 0.95× | 32.6 GiB |
| unsloth UD-IQ3_XXS | 31.6 GB | 0.020 | 94.3% | 1.4126 | 0.92× | 36.3 GiB |
| unsloth UD-Q3_K_XL | 39.0 GB | 0.0094 | 95.9% | 1.4099 | 0.87× | 43.6 GiB |
| unsloth UD-Q4_K_XL | 50.2 GB | 0.0050 | 97.1% | 1.4125 | 0.81× | 52.4 GiB |

- Splitting the same prefill at other points moved Q8_0's own logits by a KL
  of 0.0018 on the positions it touched, so the ranking holds; Q3_K_XL and
  Q4_K_XL are the closest pair.
- The tasks didn't follow the KL. BFCL multi_turn_miss_param (20 questions,
  thinking on) scored 10, 10, 9, 10 and 9 for the NVIDIA GGUF, Q2_K_XL,
  IQ3_XXS, Q3_K_XL and Q4_K_XL, and every one scored 17 of 20 on irrelevance.
  Simplified Chinese in Traditional Chinese answers (12 prompts, 3 times each)
  was 5.69% for the NVIDIA GGUF and 5.14% for Q2_K_XL, inside the spread
  between two runs of one GGUF (2.4–8.1%).
- NVIDIA's model card puts the 24 GB GGUF 2–5 points under BF16 on most of its
  benchmarks; 20-question spot checks can't resolve a gap that size.

Super, unsloth `UD-Q3_K_XL` (about half the KL of `UD-IQ3_XXS` on unsloth's
chart) against `UD-IQ3_XXS`, both streamed under `--max-memory 44G`: decode
0.84× (median of six prompts), BFCL multi_turn_miss_param 10 against 14 of 20,
irrelevance 18 against 17, Simplified Chinese 0.00% against 0.10%.

The maintainer keeps Bolt's NVIDIA 24 GB GGUF and Super's `UD-IQ3_XXS`.

Video, Bolt at 1 FPS and up to 128 frames, greedy, EVS pruning off (`0`)
against the default `0.7`:

| Set | Thinking | Questions | Pruning 0 | Pruning 0.7 | Prompt tokens |
| --- | --- | ---: | ---: | ---: | --- |
| MVBench, 3 tasks (3–20 s clips) | off | 600 | 58.0% | 57.7% | −57% |
| Video-MME long (30–60 min) | on | 102 | 41.2% | 45.1% | −61% |

Neither difference is significant (McNemar p 0.89 and 0.45). On Video-MME,
a third of the answers ran out of their 16,384 tokens while thinking and count
as wrong, and only videos up to 256 MiB were used.

## Design

Each supported model pairs a trained DFlash2 draft with Metal kernels for its
shapes. The runtime, scheduler, cache, and API are shared. Weights are
converted to the kernels' layouts as they load, with no copy on disk; kernels
ship precompiled, with no Xcode or local tuning required.
[How Splash works](https://inco.ai/blog/splash/)

## More

- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Issues and feedback](https://github.com/incoai/splash/issues)
- [Apache-2.0](LICENSE). GGUF kernels include MIT-licensed material from
  llama.cpp; see [third-party notices](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
