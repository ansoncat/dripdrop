# DripDrop 中文說明

DripDrop 是 [incoai/splash](https://github.com/incoai/splash) 的 fork（Apache-2.0，維護者修改），
加上上游還沒有的模型與功能；其餘和上游相同，上游的使用說明見 [README.md](README.md)。
英文的完整說明在 [docs/dripdrop.md](docs/dripdrop.md)。

這個 fork 多了：

- **NVIDIA Nemotron 3.5 Bolt**（74B-A9B）：自動下載 NVIDIA 的 LiLiCorr 草稿模型，支援看圖。
- **NVIDIA Nemotron 3.5 Super VL**（120B-A12B）：要自己下載 target、草稿與 mmproj，支援看圖。
  - 兩顆都能從 SSD 串流 expert（記憶體不夠放全部 expert 時），也都能看影片，並照官方做法修剪影片 token（EVS）。
  - Super 原生視窗是 1,048,576 token；Splash 最多開到 1,010,000（`--max-context` 的上限，`auto` 也以此為上限）。
  - Bolt 和 Super 建議加 `--activations bf16` 啟動。上游 1.7.2 起，M5 以後的 Mac 跑 Q8_0 prefill 預設用
    int8 activation。在我們的 64 GB M5 Pro 上，Bolt decode 約慢 4%（草稿接受數變少）、prefill 也沒變快，
    Super 常駐 expert 時的自動 context 從 205K 降到 197K token。
- **NVIDIA Nemotron 3.5 Lightning 與 Nemotron-Labs Cascade-3**（30B-A3B）：只支援文字，草稿要自己下載。Lightning 用 NVIDIA 的 NVFP4 DSpark 草稿（安裝時轉成 BF16），Cascade-3 用社群的 DFlash2 草稿（leventct 或 latencylabs）（[說明](docs/dripdrop.md#nemotron-35-lightning-and-cascade-3)）。
- **DeepSeek-V4.1-Flash** 與 DSpark 草稿：來自上游未合併的
  [incoai/splash#619](https://github.com/incoai/splash/pull/619)（Thomas Zenkel），我們移植到 1.9.1 並修正（[下面](#deepseek-v41-flash)）。
- **Qwen3.8-Flash-Next control vector**（[下面](#flash-next-control-vector)），不打算送上游。

另外改了一項上游行為：串流 expert 照 1.8.2 的方式預讀，不是 decode 時一次只讀一個（[說明](docs/dripdrop.md#streamed-expert-read-ahead)）。Nemotron 3.5 各模型與 DeepSeek-V4.1 最多同時 8 個請求；上游的模型最多 64 個。

## 實測數據

以下是維護者在一台 M5 Pro（20 核 GPU、64 GB）上量的，不是上游的數字。

decode 速度（tok/s；四次的中位數，greedy、關思考、快取命中 0 token），最後一欄是最長 prompt 的首 token 時間；Bolt、Super、DeepSeek 是 1.8.2-dripdrop.1，Lightning 與 Cascade-3 是 1.9.1-dripdrop.4：

| 模型 | 權重；activation；KV | 程式 | 英文 | 中文 | 2K 程式 | 5K 筆記 | 33K 文件 | 33K TTFT |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bolt，常駐 | NVIDIA 24 GB GGUF；bf16；int8 | 123 | 74 | 60 | 114 | 73 | 69 | 30.5 秒 |
| Super VL，expert 串流、256K context | `UD-IQ3_XXS`；bf16；int8 | 47 | 35 | 31 | 42 | 31 | 32 | 46.3 秒 |
| DeepSeek-V4.1-Flash-1214＋DSpark，串流、CED 關¹ | `UD-IQ1_S`；auto（prefill 超過 64 列用 int8）；bf16 | 31 | 19 | 19 | 29 | 25 | 21 | 91.8 秒 |
| Lightning＋NVIDIA DSpark，常駐³ | ggml-org `Q8_0`；bf16；int8 | 113 | 75 | 63 | 95 | 59 | 67 | 11.9 秒 |
| Cascade-3＋latencylabs DFlash2，常駐³ | bartowski `Q8_0`；bf16；int8 | 91 | 65 | 55 | 86 | 51 | 53 | 11.9 秒 |

¹ 用 DeepSeek 的 tokenizer，5K 與 33K 兩題約是 4.7K 與 28K token。另一次程式題對照中，Bolt 的 decode 是 115–120 tok/s，llama.cpp b11681（含 DFlash 草稿、Mamba 權重改用 Q8_0）是 45–46，約 2.5–2.6 倍（[Nemotron 實測](docs/dripdrop.md#nemotron-35-measurements)）。前三列沿用 1.8.2-dripdrop.1，沒有在 1.9.1-dripdrop.1 上重新量測；這版另做的對照見 [release notes](https://github.com/ansoncat/dripdrop/releases/tag/1.9.1-dripdrop.1)。

³ 用表中寫的草稿，要自己下載並以 `--draft-model` 指定（[Lightning 與 Cascade-3](docs/dripdrop.md#nemotron-35-lightning-and-cascade-3)）。同一場次稍後，開 `SPLASH_DSPARK_MARKOV_Q8=1` 的 Lightning 依表中題目順序是 113、79、66、97、64、70 tok/s（每題四次的中位數，兩臂各兩次）；每題都帶自己的 nonce，草稿被接受的 token 數會跟著變。

維護者自己的評測組，是先前在 1.8.0-dripdrop.1 上跑的；Qwen 兩列跑在上游 Splash 1.8.0，當參考。開思考；LiveCodeBench 與 BFCL 用 temperature 1.0、top-p 0.95，effort 要求 high；ShellBench 與 agentic coding 經 Claude Code 跑，每題上限 900 秒。題數少，差幾題的分數請審慎解讀。

| 模型 | LiveCodeBench v6（80 題） | BFCL multi-turn miss-param（40） | BFCL irrelevance（60） | ShellBench（20） | Agentic coding 通過次數（5 題各 2 次） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bolt（NVIDIA 24 GB） | 62.5% | 47.5% | 78.3% | 20% | 5/10 |
| Super VL `UD-IQ3_XXS` | 73.8% | 52.5% | 81.7% | 25% | 4/10 |
| DeepSeek-V4.1-Flash-1214 `UD-IQ1_S` | **86.3%** | 37.5% | 68.3% | 15%² | 3/10 |
| Qwen3.8-27B（oQ4e） | 67.5% | 47.5% | 78.3% | – | 6/10 |
| Qwen4-35B-A3B（`UD-Q4_K_M`） | 57.5% | 50.0% | 71.7% | 35% | **8/10** |

² DeepSeek-V4.1-Flash-1214 的 ShellBench 20 題有 17 題逾時。

另一組繁中題中，回答裡的簡體字占全部漢字的比例：Bolt 0.2%、Super 0.1%、DeepSeek-V4.1-1214 6.0%、DeepSeek-V4.1-1017 0.03%。

上游的桌面 App、Homebrew 版和 CI badge 都是上游的，不含這些改動；請用下面的預先編譯版，或從原始碼編譯。

## 分支

| 分支 | 內容 |
| --- | --- |
| `main`（預設） | 實機驗證過的版本；release 從這裡出 |
| `dev` | 合併與開發，走在 `main` 前面 |
| `splash-official` | 上游的 `main`，不改 |
| `nemotron` | Nemotron 線到 1.7.8 為止，凍結 |
| `ds41-pr619` | PR 619 加上我們在 1.7.0 上的修正，凍結 |
| `nemotron-1.*` | 先前各次合併上游 release 的分支（`nemotron-1.6` 到 `nemotron-1.7.8`），凍結 |
| `nemotron-pr` | 送上游的 Nemotron 改動（[incoai/splash#771](https://github.com/incoai/splash/pull/771)） |

同步上游以上游的 release 為單位：將 release tag 合併進 `dev`，通過[測試環境與流程](#測試環境與流程)的檢查後，`main` 才 fast-forward 過去，並發布
`<上游版號>-dripdrop.<N>`（prerelease）。

## 測試環境與流程

所有開發與測試都在同一台 Mac 上進行：M5 Pro（20 核 GPU、64 GB 統一記憶體），macOS 26.6.2。
其他 Apple silicon（M3、M4，以及任何 Max、Ultra 晶片）與其他記憶體配置都未經測試；expert 串流已在這台 Mac 上
以 `--max-memory` 限制記憶體測試，但尚未在 32 GB 的 Mac 上實際執行。

候選版本從 `dev` 進入 `main` 前，須完成以下檢查：

1. `make test-engine`（CPU 與 Metal）與 Python 測試全部通過。
2. 由三個 AI coding agent 審查，並修正已確認的問題。
3. 以實際權重執行 Bolt、Super（expert 串流）、Flash-Next＋control vector 與 DeepSeek-V4.1：
   - 逐字比對 Bolt、Super 與 Flash-Next 的 greedy 輸出與前一版。有差異時記錄分歧與後續檢查：1.9.1 這次對 Bolt、Super 與 DeepSeek-V4.1 抽樣量教師強制 KL，並看首選翻轉處舊版的 logit 差距（不能有差距 0.5 以上的翻轉）。DeepSeek-V4.1 另確認有起草。
   - 在同一場次內交替測試新舊版本的速度（舊、新、新、舊），關閉 prefix cache，並確認測試期間 Mac 沒有進入睡眠。

發布 release 前，會將壓縮檔安裝到空目錄，再以空的家目錄（`HOME`）離線啟動套件內的 server，確認能正常運作。

## 安裝預先編譯版

[1.9.1-dripdrop.4](https://github.com/ansoncat/dripdrop/releases/tag/1.9.1-dripdrop.4)：
Apple silicon、macOS 26.4 以上，沒有簽章。裝成 `dripdrop` 指令（在 `~/.local`），不會蓋掉
Homebrew 的 `splash` 或先前裝的 `splash-nemotron`。

```bash
curl -fsSL https://github.com/ansoncat/dripdrop/releases/download/1.9.1-dripdrop.4/install.sh | sh
dripdrop serve --model nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --activations bf16
```

## 編譯與啟動

需要 macOS 26.4 以上、Xcode 26 以上（含 Metal Toolchain）、Python 3.12–3.14。

```bash
git clone https://github.com/ansoncat/dripdrop.git
cd dripdrop
make -j4
./splash serve --model nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --activations bf16
```

從原始碼編出來的指令仍叫 `./splash`，只有 release 裝的叫 `dripdrop`。第一次啟動會裝 Python 套件、下載模型與草稿。
`make` 若說缺 Metal Toolchain，執行 `xcodebuild -downloadComponent MetalToolchain`。Super 的下載與啟動指令見
[docs/dripdrop.md 的 Nemotron 3.5 段](docs/dripdrop.md#nemotron-35)。

## DeepSeek-V4.1-Flash

```bash
./splash serve --model unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ1_S \
  --draft-model unsloth/DeepSeek-V4.1-Flash-1017-GGUF
```

- 移植到 1.7.8 時修了 DSpark 不起草的問題（沒修的話完全沒有草稿 token）。
- CED prefill 預設關，要開就在 server 的環境設 `SPLASH_DS41_CED=1`。它算出的頁與狀態跟完整 prefill 不同，所以
  persistent prefix cache 分開放。
- `--model-dir` 旁可以用本機的 DSpark GGUF 當 `--draft-model`。
- 實測（M5 Pro 20 核 GPU、64 GB，維護者自測），對照組是我們加過修正的 1.7.0 PR 619 版本（`ds41-pr619`），同場次交錯：
  - decode：unsloth `UD-IQ1_S` 帶 DSpark，權重原始、KV bf16、activation 預設（1.7.0 沒有 int8 prefill）、greedy、
    thinking 關、CED 關、cache 未命中；六題（42 到 28K token）17–29 tok/s，中位 20.0／20.3 對 17.6／18.7，草稿接受數相近。
    兩邊輸出不同，這是觀察到的吞吐量，不是同工作量的純引擎加速。
  - 教師強制 logits：80 個位置、冷 prefill、CED 關、activation 與 KV 都是 bf16；KL 平均 4.8e-3（中位 2.6e-4），
    top-1 有 77 個相同，不同的 3 個都是近似平手（差距 < 0.08 logit）。
  - 六題 greedy 對照（`--verify-rows all`）中，Bolt、Super `UD-IQ3_XXS` 串流與 Flash-Next＋`china-v1` 都和移植前逐字相同。

## 影片

- 送法：訊息裡放 `video_url` 或 `input_video`，內容是 base64 的 MP4／QuickTime data URL。
- 取樣：每秒 1 幀、最多 128 幀（`--video-fps`、`--video-max-frames`）。
- 修剪：預設照官方剪掉 70% 的影片 token（`--video-pruning 0.7`；`0` 不剪）。
  2 分鐘的片約 6.2K token，不剪是 16.8K。token 數與官方 processor 相同。
- 限制：單一影片最大 256 MiB、解碼最多 120 秒；只解取樣幀所在的 GOP，30–60 分鐘的片
  約 20 秒。超過約 96 MiB 的影片 base64 後會超過預設請求上限，要加
  `--max-request-size 1G`。軟體解碼、不看旋轉、不收 WebM、沒有音訊。

## Flash-Next control vector

`--control-vector` 讀 llama.cpp 格式的 control vector GGUF，在 Flash-Next 每層後把殘差流裡的
這些方向投影掉（`h -= (h·d)d`，prefill 與 verify 都做）。`--control-vector-layers FIRST-LAST`
限定層範圍；direction N 套在第 N 層後，同 llama.cpp。

```bash
./splash serve --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0 \
  --control-vector ~/models/cvec/china-v1.gguf --control-vector-layers 4-44
```

- 預設每個請求都投影；請求帶 `"control_vector": false` 就不投影（[API](docs/api.md#control-vector)）。
  兩種請求可同批跑，prefix cache 分開。
- 其他模型帶這個選項，啟動時報錯。
- 實測（Q2_0、同場次、greedy，`zjj1993/Qwen3.8-Flash-Next-uncensored-china` 的 `china-v1.gguf`、
  第 4–44 層）：24 題直接問的政治題，照官方立場回答 6 → 0、六四不再拒答；HumanEval+、BFCL
  simple／multiple 不退步，BFCL parallel 38% → 52%。一般任務裡的稱呼與框架沒變。

## 實測（M5 Pro 20 核 GPU、64 GB，維護者自測，不是上游數字）

Bolt decode 對 llama.cpp（greedy、thinking 關、同場次交錯、關 prefix cache）：

| 提示 | llama.cpp | Splash | 倍數 |
| --- | ---: | ---: | ---: |
| 程式碼 | 45–46 | 115–120 | 2.5–2.6× |
| 英文散文 | 34–40 | 62–68 | 1.6–2.0× |
| 繁中散文 | 30–32 | 49–55 | 1.6–1.9× |
| 33K token 文件解說 | 30 | 61 | 2.1× |

2K、5K、33K token 的首 token 時間都快 1.6 倍。llama.cpp 跑的是 Mamba 張量改成 Q8_0 的官方 GGUF 副本（它的 Metal
後端不跑 NVFP4 的 Mamba）；Splash 跑官方 GGUF。

影片修剪 `0` 對 `0.7`（Bolt、greedy）：

| 題組 | thinking | 題數 | 不剪 | 剪 0.7 | prompt token |
| --- | --- | ---: | ---: | ---: | --- |
| MVBench 三任務（3–20 秒） | 關 | 600 | 58.0% | 57.7% | −57% |
| Video-MME long（30–60 分鐘） | 開 | 102 | 41.2% | 45.1% | −61% |

兩組差別都不顯著（McNemar p 0.89、0.45）。Video-MME 有三分之一題在 16,384 token 內
還沒想完，算錯；也只用了 256 MiB 以下的片。

### 記憶體優化與各量化版實測（`1.7.3-nemotron.2`，256K context）

`1.7.3-nemotron.2` 修正 Nemotron-H latent MoE scratch 計算、共用 Mamba-2／MoE prefill
scratch（Super −1.28 GiB、Bolt −438 MiB）、看圖權重改為首次看圖／影片才載入（−1.57 GiB），並將
SSD 專家串流 staging 上限壓在 320 MiB（Super 1,296 → 319 MiB；Super NVFP4 專家較大，保留 410 MiB，讓長 prefill 每層最多 8 輪、不超過 Metal 的 512 個 command buffer）：

- **Super VL `UD-IQ2_XXS`（47.6 GiB）**：64 GB 上 256K context 可 100% 常駐（actual ~46.9 GiB），
  32k decode 45–46 tok/s。
- **Super VL `UD-IQ3_XXS`（55.7 GiB）**：64 GB 上 256K context 專家常駐 80–82%（decode 命中 95.5%），
  decode 達 `UD-IQ2_XXS` 的 **0.85×**（34–57 tok/s，32k 40.5 tok/s；較 1.5 舊版 0.56–0.70× 大幅提升），
  actual ~47.3 GiB。
- **Bolt `UD-Q4_K_XL`（46.7 GiB）**：64 GB 上 256K 可全常駐（actual 48.9 GiB；`--expert-memory 38G`
  94.8% 常駐、命中 98.9%、速度 1.01×），decode 為官方 24GB 版的 0.82×；但品質測試繁中洩漏較高
  （5.43% vs 2.31%）且 BFCL parallel 顯著輸 Super `UD-IQ3_XXS`（69% vs 81%，p=0.0022）。維護者日常
  使用 Bolt 官方 NVFP4 與 Super `UD-IQ3_XXS`。

⚠ **`1.7.4-nemotron.1` 之前的專家串流有錯**：Bolt 與 Super 同一組 prefill chunk 共用一份 latent 緩衝，一組有兩個以上
2,048 token chunk 的 prompt 沒有算對；專家全常駐不受影響。`1.7.4-nemotron.1` 已修。串流 Super `UD-IQ3_XXS` 修正後，
經 Claude Code 的 agentic 寫程式從 9 次過 0 次變成 8 次，約 33K token 長文件問答從 24／36 變成 36／36。本節的串流數字
（Bolt `38G`、Super `UD-IQ3_XXS`）：

- prefill 速度和每個 decode 步的時間與這個錯無關。
- 超過 2,048 token 的 prompt，decode 速度會受影響：輸出內容不同，草稿接受數也不同。修正後 Super 在這類 prompt 上的
  decode 是先前數字的 0.80–0.97×（32k 的 `40.5 tok/s` 是修正前量的）；較短的 prompt 為 0.95–1.04×。
- HumanEval+、BFCL、繁中洩漏的結果大多來自 2,048 token 以下的 prompt，應該不受影響，但沒有重跑。
- Super 官方 NVFP4 在修正後（`1.7.4-nemotron.1`）實測：專家常駐 52%（decode 命中 83%），decode 13–22 tok/s，約是串流
  `UD-IQ3_XXS` 的 0.36–0.50×。

### 量化版選擇：KL 與抽測（2026-12）

Bolt 官方 24 GB 檔（上文稱 NVFP4）其實不是全 NVFP4：routed 與 shared 專家都是 IQ2_XXS（2.06 bpw），
以 BF16 模型為 teacher 做量化感知蒸餾（QAD）回補；只有 Mamba 層是 NVFP4，embedding／output 是 Q8_0。
decode 要讀每個啟用專家的位元組，所以它比 unsloth 較大的量化版快。

對 unsloth Q8_0（專家串流）的 teacher-forced KL：三段 agentic shell 對話（各 12,288 token，Bolt 自己的
chat template）中 2,011 個 assistant 位置，`1.7.5-nemotron.1`，activation 與 KV 都是 BF16。decode 與 wired
另跑同場次交錯（KV 為預設 int8），九題中位、對官方檔：

| Bolt GGUF | 大小 | KL 平均 | top-1 | NLL（Q8_0 1.4109） | decode | wired |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA 24 GB | 22.0 GB | 0.065 | 89.7% | 1.4816 | 1.00× | 25.9 GiB |
| unsloth UD-IQ2_XXS | 22.0 GB | 0.0525 | 91.0% | 1.4523 | | |
| unsloth UD-IQ2_M | 24.6 GB | 0.042 | 91.6% | 1.4321 | | |
| unsloth UD-Q2_K_XL | 28.8 GB | 0.026 | 94.4% | 1.4128 | 0.95× | 32.6 GiB |
| unsloth UD-IQ3_XXS | 31.6 GB | 0.020 | 94.3% | 1.4126 | 0.92× | 36.3 GiB |
| unsloth UD-Q3_K_XL | 39.0 GB | 0.0094 | 95.9% | 1.4099 | 0.87× | 43.6 GiB |
| unsloth UD-Q4_K_XL | 50.2 GB | 0.0050 | 97.1% | 1.4125 | 0.81× | 52.4 GiB |

- 同一段 prefill 換切點，Q8_0 自己的 logits 在受影響的位置上 KL 動了 0.0018，所以排序可信；Q3_K_XL 和
  Q4_K_XL 之間最接近。
- 任務沒有跟著 KL 走：BFCL multi_turn_miss_param（20 題、thinking 開）官方／Q2_K_XL／IQ3_XXS／Q3_K_XL／
  Q4_K_XL 為 10／10／9／10／9，irrelevance 全部 17／20。繁中回答裡的簡體字（12 題各 3 次）官方 5.69%、
  Q2_K_XL 5.14%，落在同一顆兩輪之間的差距內（2.4–8.1%）。
- NVIDIA 的 model card 顯示 24 GB 檔在多數項目比 BF16 低 2–5 分；20 題級的抽測分辨不出這麼小的差距。

Super：unsloth `UD-Q3_K_XL`（unsloth 的圖上 KL 約是 `UD-IQ3_XXS` 的一半）對 `UD-IQ3_XXS`，兩邊都在
`--max-memory 44G` 下串流：decode 0.84×（六題中位），BFCL multi_turn_miss_param 10 對 14／20，
irrelevance 18 對 17，簡體字 0.00% 對 0.10%。

維護者維持 Bolt 官方 24 GB 檔與 Super `UD-IQ3_XXS`。

其他數字（Super、expert 串流、各量化版）見 [docs/dripdrop.md 的實測段](docs/dripdrop.md#nemotron-35-measurements)。
