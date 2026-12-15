# Context-Aware Outfit Recommendation

Code, data records and results for the manuscript *Context-Aware Semantic Construction for Multimodal Outfit
Recommendation* (ACM Transactions on Recommender Systems) and the master's thesis 《情境感知驅動的智慧穿搭推薦系統》.
[中文說明](#中文說明) follows the English text.

An outfit recommendation model (the outfit transformer with hybrid attention of the upstream code) learns from item
images and text, for two tasks: compatibility prediction (CP, whether a set of items goes together) and
conditional item retrieval (CIR, finding the missing item of an outfit). A language model gives every outfit a
context-aware description: a comfort temperature computed from the clothing insulation (CLO) and the activity (MET)
estimated from the outfit, then the weather, occasion and style it suits. The experiments measure what the
description adds over the original outfit title.

## Results

Five seeds per condition, on Polyvore Outfits (disjoint split); the full tables are in
[docs/results.md](docs/results.md).

| Metric | Original title | Context-aware description |
|---|---|---|
| CP AUC | 0.9290 ± 0.0012 | 0.9452 ± 0.0017 |
| CP FITB accuracy | 0.6366 ± 0.0038 | 0.6484 ± 0.0021 |
| CIR Recall@10 | 0.0792 ± 0.0015 | 0.0920 ± 0.0024 |
| CIR Recall@50 | 0.2314 ± 0.0042 | 0.2541 ± 0.0049 |

A training unit is one condition and one seed: CP training, then CIR training from it. The fair-subset ablation
repeats the comparison on the outfits whose description has all three parts (weather, occasion, style), and also
trains the description without one part: removing the style part costs the most; removing the weather part changes
little. [docs/limitations.md](docs/limitations.md) says what the results do not show.

## Three ways to reproduce

| Level | What it does | Hardware | Time |
|---|---|---|---|
| 1 | recompute the result tables from the published outputs and compare every file | CPU | under a minute |
| 2 | retrain one unit and compare its checkpoints (SHA-256) and metrics with the published records | one NVIDIA GPU | about 3 hours |
| 3 | retrain both runs (35 units each) from the published data folder and redo every analysis | one NVIDIA GPU | about 80 hours per run |

After the [setup](docs/reproduce.md#setup) and with the Release assets unpacked at the repository root:

```bash
bash scripts/level1_recompute_tables.sh                                     # level 1
bash scripts/level2_retrain_one_unit.sh                                     # level 2
TORS_DATA_DIR=runs/dataprep_v1_clofix TORS_PUBLISHED_DATA=1 bash scripts/level3_full_rebuild.sh   # level 3
```

Levels 2 and 3 first need the downloads and the context features: the published data folder leaves the features out
because they are computed from Polyvore text, and four commands rebuild them, byte for byte on the GPU type of the
experiment ([docs/reproduce.md](docs/reproduce.md#the-context-features)). Level 3 is shown for the main run; the legacy
run adds `--training-behavior archived` ([docs/reproduce.md](docs/reproduce.md#level-3-rebuild-both-runs)).

`python src/setup/check_inputs.py check level1` (or `level2`, `level3`) lists what a level needs and where each file
comes from. [docs/reproduce.md](docs/reproduce.md) gives every step.

All three levels start from the published data folder. Rebuilding that folder from Polyvore Outfits with the language
models, the LLM judging and the human audit form a separate procedure
([the whole experiment from the start](docs/reproduce.md#the-whole-experiment-from-the-start)): about 4 days of data
preparation and 16 of judging on a GPU with about 80 GB of memory, and two reviewers. Its CLO step needs five tables
of three publications whose terms do not allow, or do not clearly allow, redistributing them: you transcribe them
yourself ([docs/data.md](docs/data.md#the-clo-sources)). On another machine the language models write different text,
so it reproduces the conclusions, not every number. The checkpoints of the published runs are not distributed; the
records of every unit keep their SHA-256, so a retrained unit can be compared with them.

## Documents

| Document | Content |
|---|---|
| [docs/reproduce.md](docs/reproduce.md) | setup, the three levels, the whole experiment in order, what comes from where |
| [docs/results.md](docs/results.md) | the results of the published run, and where each table of the manuscript comes from |
| [docs/data.md](docs/data.md) | Polyvore Outfits, the fixed splits, the data folder, the features |
| [docs/pipeline.md](docs/pipeline.md) | the layout of the code and what each step does |
| [docs/hyperparameters.md](docs/hyperparameters.md) | every setting of the training and of the language models, read from the code |
| [docs/limitations.md](docs/limitations.md) | what limits the results and their reproduction |

## Licence and sources

The code and the documentation are under the MIT License ([LICENSE](LICENSE)). The data made for this work, listed
one by one in [LICENSE-DATA.md](LICENSE-DATA.md), are under CC BY-NC 4.0; because they describe Polyvore Outfits,
their use is also subject to its terms (academic and non-profit research). `third_party/outfit_transformer/` is the
upstream model code of *Text-Conditioned Outfit Recommendation With Hybrid Attention Layer* (MIT License, its own
`LICENSE`). Polyvore Outfits, the models, the Compendium of Physical Activities and the clothing-insulation
publications keep their own terms and are not redistributed here ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
To cite this work, use [CITATION.cff](CITATION.cff).

---

## 中文說明

本 repository 是期刊論文 *Context-Aware Semantic Construction for Multimodal Outfit Recommendation*（ACM
Transactions on Recommender Systems）與碩士論文《情境感知驅動的智慧穿搭推薦系統》的程式、資料紀錄與結果。

穿搭推薦模型（上游程式的 outfit transformer，含 hybrid attention）從單品的圖片與文字學習兩個任務：相容性預測（CP，
一組單品是否搭配）與互補單品檢索（CIR，找出一套穿搭缺少的單品）。語言模型為每套穿搭寫一段情境描述：先由穿搭估計的
衣著隔熱值（CLO）與活動量（MET）算出舒適溫度，再寫出適合的天氣、場合與風格。實驗衡量這段描述比原本的穿搭標題多帶來
多少效果。

### 結果

每個條件 5 個 seed，資料為 Polyvore Outfits（disjoint 切分）；完整表格見 [docs/results.md](docs/results.md)。

| 指標 | 原始標題 | 情境描述 |
|---|---|---|
| CP AUC | 0.9290 ± 0.0012 | 0.9452 ± 0.0017 |
| CP FITB 正確率 | 0.6366 ± 0.0038 | 0.6484 ± 0.0021 |
| CIR Recall@10 | 0.0792 ± 0.0015 | 0.0920 ± 0.0024 |
| CIR Recall@50 | 0.2314 ± 0.0042 | 0.2541 ± 0.0049 |

一個訓練單元是一個條件加一個 seed：先訓練 CP，再從它訓練 CIR。公平子集的消融實驗在描述同時含天氣、場合、風格三部分的
穿搭上重做比較，並訓練拿掉其中一部分的描述：拿掉風格部分影響最大，拿掉天氣部分影響很小。結果的限制見
[docs/limitations.md](docs/limitations.md)。

### 三種重現方式

| 層級 | 內容 | 硬體 | 時間 |
|---|---|---|---|
| 1 | 由已發布的輸出重算結果表格，逐檔比對 | CPU | 不到一分鐘 |
| 2 | 重新訓練一個單元，跟已發布的紀錄比對模型檔（SHA-256）與指標 | 一張 NVIDIA GPU | 約 3 小時 |
| 3 | 從已發布的資料資料夾重訓兩組 run（各 35 個單元），並重做全部分析 | 一張 NVIDIA GPU | 每組約 80 小時 |

完成[環境設定](docs/reproduce.md#setup)、並在 repository 根目錄解開 Release 附件後：

```bash
bash scripts/level1_recompute_tables.sh                                     # 第 1 種
bash scripts/level2_retrain_one_unit.sh                                     # 第 2 種
TORS_DATA_DIR=runs/dataprep_v1_clofix TORS_PUBLISHED_DATA=1 bash scripts/level3_full_rebuild.sh   # 第 3 種
```

第 2、3 種要先下載所需檔案並重建情境特徵：情境特徵由含 Polyvore 文字的描述算出，所以已發布的資料資料夾不附，
用四行指令就能重建，在實驗用的 GPU 型號上逐位元組相同（[docs/reproduce.md](docs/reproduce.md#the-context-features)）。
第 3 種這裡只列主結果的 run；legacy run 要加 `--training-behavior archived`
（[docs/reproduce.md](docs/reproduce.md#level-3-rebuild-both-runs)）。

`python src/setup/check_inputs.py check level1`（或 `level2`、`level3`）列出每種方式需要的檔案與來源。完整步驟見
[docs/reproduce.md](docs/reproduce.md)（英文）。

三種方式都從已發布的資料資料夾開始。從 Polyvore Outfits 用語言模型重建這個資料夾、LLM 評分與人工稽核是另一套流程
（[從頭做整個實驗](docs/reproduce.md#the-whole-experiment-from-the-start)）：在約 80 GB 記憶體的 GPU 上，資料準備約 4 天、
評分約 16 天，另外需要兩位評閱者。CLO 步驟需要三份文獻裡的五張表，因為授權不允許或沒有明確允許再散布，要自行轉錄
（[docs/data.md](docs/data.md#the-clo-sources)）。語言模型在別台機器上寫出的文字不同，所以這套流程重現的是結論，不是每個數字。
已發布 run 的模型檔不散布；每個單元的紀錄保留模型檔的 SHA-256，重訓的單元可以跟它比對。

### 授權與來源

程式與文件採 MIT License（[LICENSE](LICENSE)）。為這項研究製作的資料逐項列在 [LICENSE-DATA.md](LICENSE-DATA.md)，
採 CC BY-NC 4.0；這些資料描述的是 Polyvore Outfits 的穿搭，所以使用時也要遵守它的條款（學術與非營利研究）。
`third_party/outfit_transformer/` 是 *Text-Conditioned Outfit Recommendation With Hybrid Attention Layer* 的上游模型
程式（MIT License，附自己的 `LICENSE`）。Polyvore Outfits、各模型、Compendium of Physical Activities 與衣著隔熱值的
文獻依各自的條款使用，本 repository 不重新散布（[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。引用方式見
[CITATION.cff](CITATION.cff)。
