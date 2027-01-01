# DripDrop

DripDrop is a fork of [incoai/splash](https://github.com/incoai/splash),
modified by its maintainer, under the same [Apache-2.0 license](../LICENSE).
It adds the models and features below and changes one upstream behavior,
[streamed-expert read-ahead](#streamed-expert-read-ahead); everything else is
upstream, whose documentation in this folder applies unchanged. Commands below are a source
build's `./splash`; a release installs the same as `dripdrop`.

- [Nemotron 3.5](#nemotron-35) (Bolt and Super VL)
- [Nemotron 3.5 Lightning and Cascade-3](#nemotron-35-lightning-and-cascade-3)
- [DeepSeek-V4.1-Flash](#deepseek-v41-flash)
- [Mistral 5 Flash](#mistral-5-flash)
- [Qwen3.8-Flash-Next control vector](#qwen38-flash-next-control-vector)
- [Streamed-expert read-ahead](#streamed-expert-read-ahead)
- [Nemotron 3.5 measurements](#nemotron-35-measurements)
- [Switches](#switches)
- [Test hardware and process](#test-hardware-and-process)
- [Branches and upstream releases](#branches-and-upstream-releases)

## Nemotron 3.5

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
- Bolt, Super, Lightning, Cascade-3 and DeepSeek-V4.1 serve at most 8 requests at once
  (`--max-concurrent-requests`; upstream 1.9 raised its own limit to 64).
  More is refused at startup.
- Super's native window is 1,048,576 tokens; Splash serves it up to 1,010,000,
  the most `--max-context` takes, which is also its `auto` ceiling.
- Super's official NVFP4 GGUF loads too: its routed down projection has
  2,688-wide rows, which load as NVFP464
  ([formats](models.md#gguf-targets)).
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

Limits outside DripDrop:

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
- The kernels cover these two models' shapes and Lightning's and Cascade-3's
  ([below](#nemotron-35-lightning-and-cascade-3)) only, as for every family;
  other Nemotron-H geometries are refused until they get their own variants.
- Super's draft states its own window of 8,192 tokens; it sees the engine's
  2,048-token draft context, a compile-time size of the DFlash2 draft kernels. Its
  acceptance at 33K tokens matches short prompts', so the window stays until a
  prompt shows a drop. Its output head is the target's rounded to NVFP4.
  Since 1.9.1-dripdrop.1 the draft runs with the ε of 1e-5 its GGUF states;
  earlier releases ran it at 1e-6.
- Upgrading Super from an earlier release: start it as above, with
  `--draft-model` naming the directory of ggml-org's LiLiCorr GGUF. The
  installer converts the draft again from that file (the weights aren't
  downloaded again). A converted Super draft from an earlier release, with ε
  1e-6, is refused at startup if passed directly.

## Nemotron 3.5 Lightning and Cascade-3

NVIDIA Nemotron 3.5 Lightning 30B-A3B and Nemotron-Labs Cascade-3 30B-A3B,
which has the same architecture and was post-trained from NVIDIA's Nemotron 3
Nano 30B-A3B base, serve text alone, from GGUFs. We ran Lightning from
ggml-org's Q8_0 and Cascade-3 from bartowski's Q8_0, with `--activations bf16`.
Lightning's window is 262,144 tokens; Cascade-3's native 1,048,576 is served to
1,010,000. Our prompts went up to about 33K tokens.

Neither picks a draft automatically. Lightning's is NVIDIA's DSpark draft
(`Qwen3DSparkModel`), which NVIDIA publishes only as NVFP4
(`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark`). The installer
converts it to BF16 once, in about a second, and keeps the result in Splash's
own models folder (`.metadata/`, where Bolt's converted LiLiCorr draft goes),
not beside the download; later starts reuse it. The converted weights are
bit-identical to those we measured. Other drafts in the same format (ModelOpt
`W4A16_NVFP4`, 16-value groups, BF16 elsewhere, one `model.safetensors`)
convert the same way, and the engine then checks them as it checks any draft.
An earlier BF16 copy,
`mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-DSpark-bf16`, also loads,
but it predates NVIDIA's October 12 fix to the draft's fused MLP scales: 7 of
its 78 tensors, MLP gate and up projections, differ from NVIDIA's current
file. The target verifies every drafted token, so the draft's weights change
how many are accepted, not what the target can answer:

```bash
hf download ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF \
  NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf --local-dir ~/models/lightning
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark \
  --local-dir ~/models/lightning/dspark
./splash serve --model local/Lightning \
  --model-dir ~/models/lightning/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf \
  --draft-model ~/models/lightning/dspark --activations bf16
```

Cascade-3 has no official draft and no MTP layer. Two community DFlash2 drafts
load: `leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2` and
`latencylabs/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2`. The latencylabs draft was
trained over a 4,096-token window with a full-attention last layer; the draft
kernels attend a 2,048-token ring, so every layer of it sees the last 2,048
positions alone. Up to 2,048 tokens of context that is what it was trained on;
past them it drafts from fewer positions, which may change how many of its
tokens are accepted. The target still verifies every drafted token.

```bash
hf download bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF \
  Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf --local-dir ~/models/cascade3
hf download leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2 --local-dir ~/models/cascade3/draft
./splash serve --model local/Cascade3 \
  --model-dir ~/models/cascade3/Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf \
  --draft-model ~/models/cascade3/draft --activations bf16
```

Measured on our M5 Pro (20-core GPU, 64 GB): Q8_0 weights, BF16 activations,
BF16 KV (`--kv-format bf16`; the commands above use the default, int8), drafts
BF16 with their projections loaded as af4g64; greedy, no cached prompt tokens,
six prompts (code, English, Chinese, a 2K-token code file, a 5K-token document
and a 33K-token one), each draft between two runs without one in the same
session. Without a draft both decoded at 59–66 tok/s (54 on one run of the
33K-token prompt). Speed with a draft, as a ratio to the runs without one
(geometric mean over the six prompts):

| Model and draft | Thinking on | Thinking off |
|---|---|---|
| Lightning, NVIDIA DSpark | 1.39× | 1.22× |
| Cascade-3, leventct DFlash2 | 1.26–1.30× | 0.99–1.01× |
| Cascade-3, latencylabs DFlash2 | 1.28× | 1.02× |
| Cascade-3, NVIDIA's Lightning DSpark | 1.02–1.04× | 0.89–0.91× |
| Lightning, latencylabs DFlash2 | 0.80× | — |

Answers were capped at 512 tokens with thinking on and 256 with it off; ranges
are two sessions. Cascade-3's drafts on Lightning, and Lightning's on Cascade-3, gain
little or lose: draft each with its own.

Two later changes, measured on the same machine (Q8_0 weights, BF16
activations, int8 KV, greedy):

- On M5 and M6 GPUs, prefill chunks of more than 64 rows run both models'
  routed experts, the up projection with its ReLU² and the down projection, on
  the matrix tile that SwiGLU models already used. With the same build
  switched between the two, their logits matched the earlier passes bit for
  bit at 96 positions per model on seven prompts of up to 32K tokens; a 32K-token prefill took 3–6% less time. Models with any expert in a
  grid lookup format (IQ2_XXS, IQ3_XXS and the like), Bolt and Super among
  them, keep the earlier passes, whose sums the matrix tile would add in a
  different order; on six prompts each they answered word for word as before.
  `SPLASH_MOE_RELU2_MATRIX=0` in the server's environment keeps ReLU²
  experts on the earlier prefill passes.
- `SPLASH_DSPARK_MARKOV_Q8=1` (opt-in) loads Lightning's DSpark draft's Markov
  projection as Q8_0 instead of BF16, 53% of its bytes. With a fixed 8-row
  verification, Lightning's wall time per token fell 2.1–2.8% on five prompts,
  with thinking on and off, with the same text and the same accepted tokens.
  The target still verifies proposals before accepting them; with
  `--verify-rows auto` the setting can change which are checked and accepted.
  It needs a draft whose `markov_rank` is a multiple of 32, as NVIDIA's is.

With `--activations auto`, those prefill chunks also run the experts' up
projection on int8 rows when the chunk has enough routes per expert on
average; the down
projection stays BF16, as do all experts under BF16 activations. In one session
(Q8_0 weights, int8 KV, each prefill run twice), a 32K-token prefill took
2.7–3.2% less time than `auto` without it. At 5.3K tokens, Lightning took
1.9% less time and Cascade-3 showed no clear gain. Against BF16 activations,
mean KL at 96 positions was 0.008 without the int8 up and 0.016 with it for
Lightning, and 0.018 and 0.015 for Cascade-3. `SPLASH_MOE_RELU2_INT8=0` in the
server's environment keeps the up on BF16 activations, as does
`SPLASH_MOE_RELU2_MATRIX=0`; under `auto`, each keeps a persistent prefix cache
apart from the default one.

Smaller files, measured against the Q8_0 files above on 1.9.1-dripdrop.4 (BF16
activations, int8 KV; the reference is Q8_0, not BF16, which doesn't fit in our
46 GB limit). The experts' rows, 2,688 and 1,856 values wide, aren't
multiples of 256, so the K-quant formats can't hold them: unsloth's
`UD-Q4_K_XL` stores its experts in 5-bit and 8-bit formats, and the Cascade-3
QAT file uses 32-value blocks of 4-bit and 5-bit.

- Lightning, `unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`
  `UD-Q4_K_XL` (experts Q5_1, Q5_0 and Q8_0, the rest Q8_0): mean KL 0.0071,
  p99 0.077, top-1 99.0% at 96 positions (six sequences, cold prefill);
  decode 1.09–1.24×
  on the six prompts, with NVIDIA's DSpark draft and
  `SPLASH_DSPARK_MARKOV_Q8=1` on both sides; time to first token at 33K
  tokens 11.86 s against the Q8_0 file's 11.65 s.
- Cascade-3, `ansoncat/Nemotron-Labs-Cascade-3-30B-A3B-QAT-GGUF`, a GGUF of
  `cyankiwi/Nemotron-Labs-Cascade-3-30B-A3B-QAT` (experts Q4_1 and Q5_1 taken
  from its int4 and int5 codes without requantizing, the other projections
  Q8_0 from its BF16; cyankiwi's license): mean KL 0.022, p99 0.38, top-1 95.8%; decode
  1.12–1.30× with latencylabs' DFlash2 draft; time to first token at 33K
  tokens 11.91 s against the Q8_0 file's 11.81 s. The QAT model's training also changed its
  other weights, so this KL measures how far it is from the original, not
  quantization error alone. `mradermacher`'s `i1-Q4_K_M` (experts Q5_0 and
  Q8_0) had a higher mean KL, 0.037, but a higher top-1, 96.9%.

Neither file meets the threshold we use to call a change lossless (mean KL at
most 0.005, p99 at most 0.05), and neither was evaluated on tasks. Speed is
the median of four runs per prompt, two in each of two starts, in one session.

## DeepSeek-V4.1-Flash

DeepSeek-V4.1-Flash and its DSpark block drafter come from
[incoai/splash#619](https://github.com/incoai/splash/pull/619) by Thomas
Zenkel, which isn't merged upstream. DripDrop ports it from 1.7.0 to 1.9.3,
with these changes:

- DSpark drafts again on 1.7.8. Without the fix, the port decoded with no
  draft tokens at all.
- At most 8 requests at once, as for Bolt and Super
  ([Nemotron 3.5](#nemotron-35)).
- CED prefill is opt-in: set `SPLASH_DS41_CED=1` in the server's environment.
  It computes other pages and states than a full prefill, so its persistent
  prefix cache is kept apart from the default one.
- A local DSpark GGUF can be passed as `--draft-model` beside `--model-dir`.
- `SPLASH_MOE_CLAMP_MATRIX=1` in the server's environment (opt-in) runs the
  experts' clamped SwiGLU on the matrix tile. On `1214` `UD-IQ1_S` (auto
  activations, BF16 KV), it cut the gate and up projections' GPU time on a
  4.7K-token prompt by 9%, but the whole prefill didn't get faster in that
  run, and two short decode prompts gave mixed results. It moves the logits: at
  96 positions on six prompts, mean KL 0.012 and p99 0.078 against the default
  path, which matched bit for bit in two runs. The top token matched at 94 of 96
  positions. Its
  persistent prefix cache is kept apart from the default one.

```bash
./splash serve --model unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ1_S \
  --draft-model unsloth/DeepSeek-V4.1-Flash-1017-GGUF
```

Measured by the maintainer on an M5 Pro (20-core GPU, 64 GB), against the
maintainer's own fixes to PR 619 on 1.7.0 (`ds41-pr619`), runs alternated in
one session:

- Decode with DSpark, unsloth's `UD-IQ1_S`, original weights, BF16 KV, default
  activations (1.7.0 has no int8 prefill), greedy, thinking off, CED off, no
  cache hits: 17–29 tokens per second on six prompts of 42 to 28K tokens,
  medians 20.0 and 20.3 against 17.6 and 18.7, with about as many draft tokens
  accepted. The outputs differ, so this is the observed throughput, not a
  same-workload engine speedup.
- Teacher-forced logits on 80 positions, cold prefill, CED off, BF16
  activations and KV: mean KL 4.8e-3 (median 2.6e-4), top-1 the same on 77,
  and the three that differ were near ties (gaps under 0.08 logit).
- In a six-prompt greedy check (`--verify-rows all`), Bolt, streamed Super
  `UD-IQ3_XXS` and Flash-Next with `china-v1` matched their pre-port outputs
  word for word.

## Mistral 5 Flash

Upstream 1.9.3 runs Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`). DripDrop adds
Flash, `mistralai/NemoChonk-Flash-422B-A24B-Preview`: its layer layout, a
router bias added to the logits over 256 slots, and the gated decay clamped to
its lower bound. On a 64 GB Mac its experts stream from the SSD.

Which GGUF: `magnitudedev/NemoChonk-Flash-422B-A24B-Preview-GGUF` `IQ2_XXS`
(124.7 GB, one file). In the maintainer's tests ISTA-DASLab's GSQ-RCO `IQ2_XXS`
wrote broken Traditional Chinese, both here and on llama.cpp, and Xylolabs'
`IQ1_M` did too in a quick check here. The magnitudedev file didn't. Flash has
no draft model.

```bash
SPLASH_NEMOCHONK_MTP=1 ./splash serve --model local/Flash \
  --model-dir NemoChonk-Flash-422B-A24B-Preview-IQ2_XXS.gguf \
  --weights original --activations bf16 --max-memory 46G
```

Without a draft, two optional sources propose tokens for the target to verify:

- `SPLASH_LOOKUP_WITHOUT_DRAFT=1`: copies from the prompt and output (lookup
  chains), on any model without a draft.
- `SPLASH_NEMOCHONK_MTP=N` (1–9): the GGUF's multi-token prediction (nextn)
  block drafts N tokens a cycle. It also turns on lookup chains. Where a lookup
  chain and the block disagree on the first token, the block's token is
  proposed. Past the first token the block reruns over its own output, for one
  request at a time. The block stays resident (about 6.5 GB with its MXFP4
  experts), so fewer streamed experts fit.

Measured by the maintainer on an M5 Pro (20-core GPU, 64 GB), `--max-memory
46G`, `IQ2_XXS` original weights, BF16 activations, int8 KV, thinking on,
three prompts (English, code, Chinese), runs alternated in one session:

- Decode, greedy, two runs averaged: 17.3–18.3 tokens per second without
  proposals, 19.0–21.2 with `SPLASH_NEMOCHONK_MTP=1` (1.10–1.17×; code's 1.10×
  is within the drift between sessions), 18.5–20.5 with lookup chains alone.
  That run preferred a lookup chain whenever there was one; preferring the
  block's token where they disagree (as now) then verified 10–25% fewer rows
  without fewer accepted, measured once, not against no proposals.
- Depth: 1 was fastest. Depth 2 was 0–9% slower and depth 3 4–16% slower:
  on this Mac each extra verified row reads experts that missed the cache,
  15–20 ms a row. Depths 2 and 3 may pay off where the experts fit in memory.
- Under `--verify-rows auto`, greedy outputs can differ between runs, as they
  do with Bolt's draft: how many rows a cycle verifies changes, and near-ties
  can flip. `--verify-rows all` repeated them word for word.

## Qwen3.8-Flash-Next control vector

Not proposed upstream.

`--control-vector` takes a llama.cpp control-vector GGUF and projects its
directions out of Flash-Next's residual streams, `h -= (h·d)d` after each
layer, in prefill and verify alike. `--control-vector-layers FIRST-LAST`
limits it to those layers; direction N applies after layer N, as in llama.cpp.

```bash
./splash serve --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0 \
  --control-vector ~/models/cvec/china-v1.gguf --control-vector-layers 4-44
```

- Every request is projected; send `"control_vector": false` to leave it out
  for one request ([API](api.md#control-vector)). Projected and plain
  requests batch together and keep separate prefix caches.
- Other models refuse the option at startup.
- With `china-v1.gguf` from `zjj1993/Qwen3.8-Flash-Next-uncensored-china`
  on layers 4–44, measured here (Q2_0, same session, greedy): answers to
  24 direct political questions stopped stating the official line (6 → 0)
  and stopped refusing June 4th; HumanEval+ and BFCL simple and multiple
  didn't drop, and BFCL parallel went from 38% to 52%. Names and framing
  inside ordinary tasks didn't change.

## Streamed-expert read-ahead

During decode, upstream 1.9.1 and 1.9.2 read ahead only the first predicted expert of
the next streamed MoE block that isn't in memory, so its guesses don't compete
with reads the step needs. DripDrop queues every predicted expert of that block
that isn't in memory, as 1.8.2 did; free staging space and the next demand
load limit how many reads finish. Experts held in memory aren't affected.

Measured by the maintainer on an M5 Pro (20-core GPU, 64 GB), against the same
build with upstream's limit:

- Speed, the two builds alternated in one session, one request at a time, six
  prompts, greedy, thinking off, the default verification settings, no cached
  prompt tokens: streamed Super `UD-IQ3_XXS` (BF16 activations, int8 KV)
  decoded 4.4% faster on average, and DeepSeek-V4.1-Flash-1214 `UD-IQ1_S` with
  DSpark (auto activations, BF16 KV, CED off) 5.2% faster, up to 8.6% on one
  prompt. Experts read ahead per load rose from 0.95 to 4.5 on Super and from
  0.92 to 1.8 on DeepSeek-V4.1, and the expert hit rate stayed about the same.
  The program read about 54% (Super) and 26% (DeepSeek-V4.1) more expert bytes,
  which isn't the same as physical SSD traffic.
- Text, in a separate single-request run with `--verify-rows all`: both builds
  returned the same text on all six prompts, on each model.
- DeepSeek-V4.1 with four requests sent at once (its default), four batches per
  build: observed total throughput, including the wait for the first token,
  averaged 8.88 against 8.08 tokens per second. Output lengths varied between
  batches, so this isn't a same-workload speedup, and the texts weren't
  compared.

## Nemotron 3.5 measurements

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

### Choosing a quantization (December 2026)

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

## Switches

The fork's settings in addition to upstream's. Set environment variables before
starting the server; pass options to `splash serve`. "Logits" says whether a
setting changes the numbers the model computes; where it does and the
persistent prefix cache keeps it apart, a cache written under one setting isn't
read under the other.

Options:

- `--control-vector PATH`, `--control-vector-layers FIRST-LAST`: Flash-Next's
  control vector ([above](#qwen38-flash-next-control-vector)). Changes the
  logits; a request with `"control_vector": false` gets the model's own.
  Prefixes are keyed separately.
- `--host-reserve SIZE`: spare host memory that caches and streamed experts
  leave for the Mac's other apps before they grow ([server.md](server.md)).
  Changes memory headroom, not model precision.
- `--video-fps`, `--video-max-frames`, `--video-pruning`: Nemotron 3.5's video
  input ([above](#nemotron-35)).

Nemotron-H (Bolt, Super, Lightning, Cascade-3):

- `SPLASH_MOE_RELU2_MATRIX=0`: ReLU² experts keep the earlier prefill passes
  instead of the matrix tile. Same logits under BF16 activations; under `auto`
  it also turns off both the per-row int8 up and block-INT8 passes below, and
  its cache is kept apart.
- `SPLASH_MOE_RELU2_DECODE_MATRIX=1` (off by default): also run non-grid-lookup
  ReLU² experts on the matrix tile during decode (verified on Lightning `Q8_0`:
  0 verbatim diffs on greedy probes, flat within < 1% noise).
- `SPLASH_NEMOTRON_OVERLAP=1` (off by default): overlap routed MoE routing
  with the shared dense FFN (`sharedUp → relu_squared → sharedDown`) during
  decode via `CommandGraph::pair` (0 verbatim diffs on greedy probes; flat
  within noise on Bolt `24GB` and `UD-Q3_K_XL`).
- `SPLASH_MOE_RELU2_INT8=0`: under `auto`, turns off both per-row int8 up and
  block-INT8 passes so ReLU² experts stay on BF16 activations. Changes the
  logits; cache kept apart.
- `SPLASH_MOE_RELU2_BLOCK_INT8=0`: under `auto`, turns off the 1.9.3 ungated
  block-INT8 MoE prefill (`moe_expert_int8_<fmt>_up_s0` + `_down_s0`) for
  ReLU² blocks whose hidden and intermediate sizes are multiples of 256 and at
  most 4,096 (`wholeInt8Blocks()`, Bolt) and whose up/down formats are both in
  `QUANT_MOE_INT8_BLOCK/GROUP_FORMATS` (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ3_XXS`,
  `IQ3_S`). On by default under `auto` (and disabled by `MATRIX=0` or `INT8=0`);
  the active default carries its own persistent cache namespace line so it does
  not reuse pre-block-INT8 `auto` caches. On mixed-format Bolt models, non-block
  layers still keep the 24-route threshold for per-row int8 up. Measured on Bolt
  `24GB` (`IQ2_XXS`): +3.4–4.4% prefill over `auto` (+8.2–11.8% over `bf16`),
  100% top-1 agreement (96/96 multi-chunk 6.4K prefixes), mean KL `1.92e-3`;
  Bolt `UD-IQ3_XXS` +15.1–18.9% and `UD-Q3_K_XL` +8.6–12.0% prefill over `bf16`.
- `SPLASH_DSPARK_MARKOV_Q8=1` (off by default): Lightning's DSpark draft's
  Markov projection as Q8_0. This quantizes only the draft projection: the
  target still verifies its proposals, and with `--verify-rows auto` it can
  change which rows the target scores. The draft's `markov_rank` must be a
  multiple of 32.
- `SPLASH_NEMOTRON_TREE=0` or `=1`: verifies drafts as a tree. On by default
  with all experts resident, off when they stream; a Markov draft still
  proposes one chain. The target still verifies every accepted token.
  `SPLASH_NEMOTRON_TREE_MAX_ROWS=N` caps the verified rows, with the tree on
  (8 by default) or off (16).
- `SPLASH_MAMBA2_PREFILL=slices`: the Mamba-2 prefill's earlier slices of up
  to 16 rows instead of one run between state captures; their end states
  match. For comparing the two.
- `SPLASH_MAMBA2_SCAN_ROWS=8`, `16`, `32` or `64` (the default): state rows per
  threadgroup of the Mamba-2 prefill scan, for tuning. The kernel tests compare
  all four widths bit for bit; other values are refused at the first prefill.

DeepSeek-V4.1-Flash:

- `SPLASH_DS41_CED=1` (off by default): CED prefill
  ([above](#deepseek-v41-flash)). Changes the logits; cache kept apart.
  `SPLASH_DS41_CED_LOG=1` logs the chunks and layers it skips, when CED is
  active.
- `SPLASH_MOE_CLAMP_MATRIX=1` (off by default): clamped SwiGLU experts on the
  matrix tile ([above](#deepseek-v41-flash)). Changes the logits; cache kept
  apart.

Mistral 5 ([above](#mistral-5-flash)):

- `SPLASH_NEMOCHONK_MTP=N` (1–9, off by default): the nextn block drafts N
  tokens a cycle, on a NemoChonk GGUF that has one and no draft model. The
  target verifies every token; under `--verify-rows auto` greedy outputs can
  still differ between runs ([above](#mistral-5-flash)).
- `SPLASH_LOOKUP_WITHOUT_DRAFT=1` (off by default, any model without a draft):
  lookup chains, verified by the target.
- `SPLASH_CYCLE_TRACE` (any value): a diagnostic, one stderr line a decode
  cycle (rows, time, streamed expert reads), on a model whose experts stream.

Paged attention (models other than DeepSeek-V4.1-Flash and Inkling 2):

- `SPLASH_ATTENTION_Q8Q=1` (an experiment, off by default): with int8 KV, lets
  eligible paged attention run int8 queries where the model doesn't otherwise:
  under BF16 activations, and under `auto` for models whose `auto` quantizes
  every step's activations, such as Muse Glimmer. Projection and expert
  precision don't change. On Lightning (Q8_0 weights, BF16 activations, int8
  KV), cold prefill logits against BF16 queries: mean KL 0.0089, p99 0.21,
  past our KL threshold; a 32K-token prefill took 1.8–2.8% less time. Its
  cache is kept apart wherever `auto` doesn't already run int8 queries.

`DEEPSEEK41_*` variables are read only by `dev/tools/deepseek41_forward.mm`, a
development tool, not by the server.

## Test hardware and process

All development and testing take place on a single Mac: an M5 Pro with a
20-core GPU and 64 GB of unified memory, running macOS 26.6.2. The fork has
not been tested on other Apple silicon (M3, M4, or any Max or Ultra chip) or
with other memory configurations. Expert streaming has been tested on this Mac with
`--max-memory`, but not on a 32 GB Mac.

Before a build moves from `dev` to `main`, it goes through these checks:

1. `make test-engine` (CPU and Metal) and the Python test suite pass; a
   release's notes list any exception.
2. Three AI coding agents review the change, and confirmed issues are fixed.
3. Bolt, Super with streamed experts, Flash-Next with its control vector, and
   DeepSeek-V4.1 are run on real weights:
   - Greedy outputs from Bolt, Super and Flash-Next are compared with the
     previous build word for word. Where they differ, the divergences and the
     checks that followed are recorded: for 1.9.2, teacher-forced KL on
     sampled positions for Bolt and Super, and the old build's
     logit gap wherever the top choice flipped (no flip with a gap of 0.5 or
     more). DeepSeek-V4.1 is also checked for draft activity.
   - Speed is measured in the same session, alternating builds (old, new,
     new, old) with the prefix cache disabled, verifying that the Mac did not
     sleep during the run.

Before a release is published, its archive is installed into an empty
directory, and the packaged server is started offline with an empty home
directory (`HOME`).

## Branches and upstream releases

| Branch | What it holds |
| --- | --- |
| `main` (default) | the fork, verified on real models; releases come from here |
| `dev` | merges and development, ahead of `main` |
| `splash-official` | upstream's `main`, unchanged |
| `nemotron` | the Nemotron line up to 1.7.8, frozen |
| `ds41-pr619` | PR 619 with the maintainer's fixes on 1.7.0, frozen |
| `nemotron-1.*` | each earlier merge with an upstream release (`nemotron-1.6` to `nemotron-1.7.8`), frozen |
| `nemotron-pr` | the Nemotron changes proposed upstream in [incoai/splash#771](https://github.com/incoai/splash/pull/771) |

DripDrop follows upstream's releases, not each commit. For each release, the
release tag is merged into `dev` and goes through the checks in
[Test hardware and process](#test-hardware-and-process). Only then does `main`
fast-forward to that commit, and a release `<upstream version>-dripdrop.<N>`
(a prerelease) follows.
