# DripDrop 中文說明

DripDrop 是 [incoai/splash](https://github.com/incoai/splash) 的 fork（Apache-2.0，維護者修改），
加上上游還沒有的模型與功能；其餘和上游相同，上游的使用說明見 [README.md](README.md)。
本頁是摘要，章節順序同英文的完整說明 [docs/dripdrop.md](docs/dripdrop.md)；指令、開關與數字以英文版為準。
以前各版的數字與已修正的錯誤見 [docs/dripdrop-history.md](docs/dripdrop-history.md)。

- [安裝與編譯](#安裝與編譯)
- 模型：[Nemotron 3.5 Bolt 與 Super VL](#nemotron-35-bolt-與-super-vl)、[Lightning 與 Cascade-3](#lightning-與-cascade-3)、
  [DeepSeek-V4.1-Flash](#deepseek-v41-flash)、[Mistral 5 Flash](#mistral-5-flash)、[Flash-Next control vector](#flash-next-control-vector)
- [對上游行為的改動](#對上游行為的改動)
- [實測](#實測)
- [測試環境與流程](#測試環境與流程)
- [分支](#分支)

## 安裝與編譯

上游的桌面 App、Homebrew 版和 CI badge 都不含這些改動。預先編譯版
[1.9.3-dripdrop.2](https://github.com/ansoncat/dripdrop/releases/tag/1.9.3-dripdrop.2)：
Apple silicon、macOS 26.4 以上，沒有簽章。裝成 `dripdrop` 指令（在 `~/.local`），不會蓋掉
Homebrew 的 `splash` 或先前裝的 `splash-nemotron`。

```bash
curl -fsSL https://github.com/ansoncat/dripdrop/releases/download/1.9.3-dripdrop.2/install.sh | sh
dripdrop serve --model nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --activations bf16
```

從原始碼編譯：需要 macOS 26.4 以上、Xcode 26 以上（含 Metal Toolchain）、Python 3.12–3.14。

```bash
git clone https://github.com/ansoncat/dripdrop.git
cd dripdrop
make -j4
./splash serve --model nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --activations bf16
```

從原始碼編出來的指令仍叫 `./splash`，只有 release 裝的叫 `dripdrop`。第一次啟動會裝 Python 套件、下載模型與草稿。
`make` 若說缺 Metal Toolchain，執行 `xcodebuild -downloadComponent MetalToolchain`。

## Nemotron 3.5 Bolt 與 Super VL

- Bolt（74B-A9B）：自動下載 NVIDIA 的 LiLiCorr 草稿，支援看圖。
- Super VL（120B-A12B）：要自己下載 target、ggml-org 的 LiLiCorr 草稿與 mmproj（指令見[英文版](docs/dripdrop.md#nemotron-35)），支援看圖。
  維護者日常用 `UD-IQ3_XXS`、`--max-memory 46G` 串流 expert。
- 兩顆都能從 SSD 串流 expert，也都能看影片：`video_url` 或 `input_video`，base64 MP4／QuickTime；
  每秒 1 幀、最多 128 幀，預設照官方剪掉 70% 的影片 token（`--video-pruning 0.7`；`0` 不剪）。
- Super 建議加 `--activations bf16`（`auto` 量不出差別）。Bolt 是取捨：1.9.3-dripdrop.2 同場次，`UD-IQ3_XXS` 用 `auto` 首 token 時間少 18–20%，程式題 decode 慢 7–8%（草稿接受率 0.74 對 0.80；decode 本身走同樣的 kernel），其他題差距在 4% 內；對 bf16 的 KL 平均 0.0035、p99 0.031。官方 24 GB 檔 1.9.3 起 `auto` prefill 快 8–12%。
- 量化選擇：Bolt 官方 24 GB 檔的專家其實是 IQ2_XXS＋QAD；KL 與抽測（[英文版](docs/dripdrop.md#choosing-a-quantization-december-2026)）
  顯示任務分數沒有跟著 KL 走，維護者維持 Bolt 官方 24 GB 檔與 Super `UD-IQ3_XXS`。

限制：

- Super 要用 ggml-org 的 LiLiCorr，unsloth 的和官方設定不符。
- 最多同時 8 個請求。
- Mamba-2 狀態只有 fp32，`--state-format bf16` 會被拒。
- 影片軟體解碼、不看旋轉、不收 WebM、沒有音訊；單片最大 256 MiB、解碼最多 120 秒，超過約 96 MiB 要加 `--max-request-size 1G`。
- kernel 只涵蓋 Bolt／Super／Lightning／Cascade-3 的形狀，其他 Nemotron-H 會被拒。
- Super 草稿標示 8,192 token 視窗，引擎草稿只看 2,048；33K 時接受數和短 prompt 相同，暫不改。
- 從舊版升級 Super：`--draft-model` 指向 ggml-org LiLiCorr GGUF 的目錄，重新轉換；舊版轉好的草稿（ε 1e-6）直接給會被拒。
- Super 原生視窗 1,048,576，Splash 最多開到 1,010,000。
- expert 串流只在 64 GB 上以 `--max-memory` 模擬，未在 32 GB 的 Mac 實跑；Super 官方 NVFP4 沒做任務評測。

## Lightning 與 Cascade-3

NVIDIA Nemotron 3.5 Lightning 與 Nemotron-Labs Cascade-3（30B-A3B），只支援文字，草稿要自己下載：
Lightning 用 NVIDIA 的 NVFP4 DSpark 草稿（安裝時轉成 BF16），Cascade-3 用社群的 DFlash2 草稿（leventct 或 latencylabs；速度表用 latencylabs）。
指令、草稿對照、prefill 改動與較小量化檔（Lightning `UD-Q4_K_XL`、Cascade-3 QAT GGUF）的 KL 見[英文版](docs/dripdrop.md#nemotron-35-lightning-and-cascade-3)。

`--activations auto`（int8 prefill，KL 較大）同場次對 `bf16`：首 token 時間 5K 少 8／13%、33K 少 13／17%（Lightning／Cascade-3），decode 分不出。

限制：

- 最多同時 8 個請求；Mamba-2 狀態只有 fp32。
- 實測只到約 33K token，沒到完整視窗。
- 兩顆與較小量化檔都沒做任務評測；較小量化檔未達無損 KL 門檻。
- Cascade-3 latencylabs 草稿訓練視窗 4,096，引擎草稿只看最後 2,048。
- Lightning 預設 template 會丟掉前幾輪的思考；要保留請用自己的 `--chat-template-file`。

## DeepSeek-V4.1-Flash

來自上游未合併的 [incoai/splash#619](https://github.com/incoai/splash/pull/619)（Thomas Zenkel），我們移植到 1.9.3 並修正
（DSpark 起草、最多 8 個請求、CED prefill 改為選用 `SPLASH_DS41_CED=1`、可用本機 DSpark GGUF）。

```bash
./splash serve --model unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ1_S \
  --draft-model unsloth/DeepSeek-V4.1-Flash-1017-GGUF
```

建議加 `--activations bf16`：`auto` 會讓 prefill 走 int8（有損），但同場次量不出變快。本文件的實測用的是 `1214`（`--model unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_S`）；上游 README 那段 DeepSeek 是 PR 619 原文，講的是 `1017` `IQ1_M`。

限制：

- 最多同時 8 個請求。
- `1214` 繁中回答的簡體字 6.0%（`1017` 0.03%）。
- release smoke 中，無工具的中文題會出現未解析的 `<｜DSML｜` 片段。
- ShellBench 20 題有 17 題逾時（每題 900 秒）。

## Mistral 5 Flash

NemoChonk-Flash-422B-A24B，expert 從 SSD 串流；用 magnitudedev 的 `IQ2_XXS`（ISTA-DASLab GSQ-RCO `IQ2_XXS` 與 Xylolabs `IQ1_M` 繁中會壞）。
沒有草稿模型；`SPLASH_NEMOCHONK_MTP=N`（1–9，預設關；64 GB 建議 1）用 GGUF 內的 nextn 層做多 token 預測，也會同時開 lookup chain。

```bash
SPLASH_NEMOCHONK_MTP=1 ./splash serve --model local/Flash \
  --model-dir NemoChonk-Flash-422B-A24B-Preview-IQ2_XXS.gguf \
  --weights original --activations bf16 --max-memory 46G
```

限制：

- 深度大於 1 只能單一請求，在 64 GB 上也比較慢。
- `reasoning_effort: "none"` 關不掉它的思考。
- `--verify-rows auto` 下 greedy 輸出每次可能不同；`--verify-rows all` 逐字重現。
- 品質只做過繁中、程式碼、tool call 快測。

## Flash-Next control vector

`--control-vector` 讀 llama.cpp 格式的 control vector GGUF，在 Flash-Next 每層後把殘差流裡的這些方向投影掉；
`--control-vector-layers FIRST-LAST` 限定層範圍。不打算送上游。

```bash
./splash serve --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0 \
  --control-vector ~/models/cvec/china-v1.gguf --control-vector-layers 4-44
```

- 預設每個請求都投影；請求帶 `"control_vector": false` 就不投影，兩種可同批跑、prefix cache 分開。其他模型帶這個選項會在啟動時報錯。
- 實測（`china-v1.gguf`、第 4–44 層）：24 題直接問的政治題，照官方立場回答 6 → 0、六四不再拒答；HumanEval+、BFCL simple／multiple 不退步，BFCL parallel 38% → 52%。

## 對上游行為的改動

- 串流 expert 照 1.8.2 的方式預讀（上游 1.9.1 起 decode 時只預讀一個）：串流 Super decode 快 4.4%、DeepSeek-V4.1 快 5.2%，輸出逐字相同。
- Nemotron 3.5 各模型與 DeepSeek-V4.1 最多同時 8 個請求；其餘家族（含本 fork 的 Mistral 5 Flash）最多 64 個。

## 實測

維護者在一台 M5 Pro（20 核 GPU、64 GB）上量的，不是上游的數字。decode 速度（1.9.3-dripdrop.2，tok/s；兩次開機各兩輪、四次中位數，greedy、除 Flash 外關思考、快取命中 0 token），最後一欄是最長 prompt 的首 token 時間：

| 模型 | 程式 | 英文 | 中文 | 2K 程式 | 5K 筆記 | 33K 文件 | 33K TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bolt `UD-IQ3_XXS`，常駐 | 132 | 79 | 59 | 145 | 72 | 69 | 24.3 秒 |
| Super VL `UD-IQ3_XXS`，串流 | 53 | 39 | 33 | 49 | 37 | 38 | 42.6 秒 |
| DeepSeek-V4.1-Flash-1214＋DSpark，串流 | 28 | 19 | 19 | 26 | 25 | 20 | 84.5 秒 |
| Lightning＋NVIDIA DSpark | 121 | 83 | 68 | 105 | 70 | 73 | 11.0 秒 |
| Cascade-3＋latencylabs DFlash2 | 98 | 68 | 61 | 96 | 65 | 59 | 10.8 秒 |
| Mistral 5 Flash，串流、MTP 1、思考開¹ | 21 | 21 | 21 | 21 | 18 | 18 | 55.6 秒 |

¹ 思考關不掉，token 數含思考；首 token 時間算到第一個思考 token。Flash 的 `auto` 等同 `bf16`（沒有涵蓋其有 gate 專家的 int8 路徑）。

`auto` 對 `bf16` 的同場次結果見[英文版](docs/dripdrop.md#auto-or-bf16-activations)。

各列的版本、精度與註腳、Bolt 對 llama.cpp（程式碼 decode 2.5–2.6 倍）、品質評測（LiveCodeBench、BFCL、ShellBench、agentic coding）、
繁中簡體字比例與影片修剪的結果，見[英文版實測段](docs/dripdrop.md#measurements)。

## 測試環境與流程

所有開發與測試都在同一台 M5 Pro（20 核 GPU、64 GB）、macOS 26.6.2 上；其他 Apple silicon 與記憶體配置都未經測試，
expert 串流未在 32 GB 的 Mac 實跑。候選版本從 `dev` 進 `main` 前：

1. `make test-engine`（CPU 與 Metal）與 Python 測試全部通過；有例外時寫在 release notes。
2. 三個 AI coding agent 審查，修正已確認的問題。
3. 以實際權重跑 Bolt、Super（串流）、Flash-Next＋control vector、DeepSeek-V4.1：greedy 輸出與前一版逐字比對（有差異時記錄分歧與後續檢查），
   同場次交替量新舊版速度（舊、新、新、舊），關 prefix cache，確認沒有睡眠。
4. fork 加的其他模型（Lightning、Cascade-3、Mistral 5 Flash）做簡短 smoke 測試，寫在 release notes；前一版已有的模型，輸出也和前一版逐字比對（Mistral 5 Flash 從 1.9.3-dripdrop.2 才加入）。

發布前，壓縮檔安裝到空目錄，以空的 `HOME` 離線啟動套件內的 server。

## 分支

- `main`（預設）：實機驗證過的版本，release 從這裡出。
- `dev`：合併與開發，走在 `main` 前面。
- `splash-official`：上游的 `main`，不改。
- `nemotron`、`ds41-pr619`、`nemotron-1.*`：先前的線與合併分支，凍結。
- `nemotron-pr`：送上游的 Nemotron 改動（[incoai/splash#771](https://github.com/incoai/splash/pull/771)）。

同步上游以上游的 release 為單位：release tag 合併進 `dev`，通過上述檢查後 `main` 才 fast-forward，並發布 `<上游版號>-dripdrop.<N>`（prerelease）。
