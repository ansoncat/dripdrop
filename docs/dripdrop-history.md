# DripDrop history

Measurements and fixes from earlier DripDrop releases, kept for the record.
Each section names the release it was measured on; none of it describes the
current release unless [docs/dripdrop.md](dripdrop.md) repeats it. Measured by
the fork's maintainer on an M5 Pro (20-core GPU, 64 GB); not upstream's
numbers.

- [Streamed experts before 1.7.4-nemotron.1](#streamed-experts-before-174-nemotron1)
- [Memory optimizations (1.7.3-nemotron.2)](#memory-optimizations-173-nemotron2)
- [DeepSeek-V4.1 port against PR 619 on 1.7.0](#deepseek-v41-port-against-pr-619-on-170)

## Streamed experts before 1.7.4-nemotron.1

Chunks of a streamed prefill group shared one latent buffer, so on Bolt and
Super a prompt prefilled in groups of two or more 2,048-token chunks was
prefilled wrong. Resident runs weren't affected. 1.7.4-nemotron.1 fixes this.
On streamed Super `UD-IQ3_XXS`, the fix took agentic coding through Claude Code
from 0 to 8 of 9 runs passed, and answers on a ~33K-token document from 24 to
36 of 36.

For the streamed figures in the next section (Bolt at `20G` and `38G`, Super
`UD-IQ3_XXS`):

- Prefill speed and the time of each decode step don't depend on the bug.
- Decode speed on prompts over 2,048 tokens does, through what the model
  writes and so how many draft tokens it accepts. After the fix, Super's
  decode on such prompts measured 0.80–0.97× the earlier figures (the 32K
  figure `40.5` was measured before the fix). Shorter prompts measured
  0.95–1.04×.
- The HumanEval+, BFCL and Traditional Chinese results come mostly from
  prompts under 2,048 tokens and probably weren't affected, but haven't been
  rerun.

The Super NVFP4 row below was measured after the fix.

## Memory optimizations (1.7.3-nemotron.2)

- **Bolt with streamed experts**, `--max-memory 20G`: about 0.7× the resident
  decode speed, with logits bit-identical to resident on an early build (80
  prefixes). This was simulated on the 64 GB Mac and hasn't been run on a 32 GB
  one.
- 1.7.3-nemotron.2 fixed Nemotron-H latent MoE prefill scratch sizing, aliased
  Mamba-2/MoE prefill scratch (−1.28 GiB on Super, −438 MiB on Bolt), deferred
  RADIO vision weight loading until the first image or video (−1.57 GiB), and
  capped streamed expert staging at 320 MiB (Super staging 1,296 → 319 MiB;
  Bolt widest layer 387 → 320 MiB; Super NVFP4 keeps 410 MiB so a long prefill
  chunk takes at most 8 load rounds per layer and stays within Metal's 512
  command buffers). On 64 GB, Super `UD-IQ2_XXS` then stayed 100% resident at
  256K context (~46.9 GiB actual), and Super `UD-IQ3_XXS` streamed at 80–82%
  residency (95.5% decode hit rate) at full 256K context with 0.85×
  `UD-IQ2_XXS` decode speed (up from 0.56–0.70× on 1.5).

GGUFs on 64 GB at 256K context:

- **Bolt, NVIDIA NVFP4 (24 GB)**: resident (~25.0 GiB actual); the decode
  baseline.
- **Bolt, unsloth UD-IQ2_XXS**: resident; decode 0.94–1.19×.
- **Bolt, unsloth UD-Q4_K_XL (46.7 GiB)**: resident (48.9 GiB actual), or
  94.8% resident with `--expert-memory 38G` (98.9% hit rate); decode 0.82×
  (1.01× at `38G`).
- **Super VL, unsloth UD-IQ2_XXS (47.6 GiB)**: resident (~46.9 GiB actual);
  Super's baseline, 0.54–0.75× Bolt.
- **Super VL, unsloth UD-IQ3_XXS (55.7 GiB)**: 80–82% resident, streamed
  (~47.3 GiB actual); decode 0.85× (34–57 tok/s; 32K 40.5, before the fix
  above).
- **Super VL, ggml-org NVFP4 (71.6 GiB)**: 52% resident, streamed (83% decode
  hit rate); decode 0.36–0.50× streamed `UD-IQ3_XXS` (13–22 tok/s;
  1.7.4-nemotron.1, after the fix).

On HumanEval+, BFCL and a Traditional Chinese check, Super's `UD-IQ2_XXS` and
`UD-IQ3_XXS` showed no statistically significant difference (Super's NVFP4
wasn't measured). Bolt's `UD-Q4_K_XL` improved BFCL multiple over NVIDIA's NVFP4
(96% vs 91%, p = 0.021), but leaked more Simplified Chinese (5.43% vs 2.31%) and
trailed Super `UD-IQ3_XXS` on BFCL parallel (69% vs 81%, p = 0.0022) at the same
~53.5 GiB wired footprint.

## DeepSeek-V4.1 port against PR 619 on 1.7.0

Against the maintainer's own fixes to PR 619 on 1.7.0 (`ds41-pr619`), runs
alternated in one session, on the port to 1.7.8:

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
- DSpark drafts again from this port on. Without the fix, the port decoded
  with no draft tokens at all.
