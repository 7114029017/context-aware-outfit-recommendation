# 驗收報告（2026-11-23）

依凍結的 `reproduction/docs/acceptance_criteria.md`（SHA-256 `484e5dc8d0bb43d3…`）產生；程式 `reproduction/scripts/acceptance_report.py`，數字都由 run 的輸出檔讀取。第二層是報告用的判定規則：和前版論文不同，不等於流程沒有重現。

**最終結果：PASS**（第一層 PASS；第二層 全部項目已報告）

正文主要結果：`full_20261025T021859Z`（修正困難負例）；對照：`full_20261018T110611Z`（照原樣）。

## 第一層：執行與資料完整性

| # | 檢查 | 結果 | 依據 |
|---|---|---|---|
| 1-1 | 資料版本：兩組 run 都用凍結的正式資料 | PASS | full_20261025T021859Z: reproduction/runs/dataprep_v1_clofix; full_20261018T110611Z: reproduction/runs/dataprep_v1_clofix |
| 1-2 | 雜湊與 ID：凍結檔案未改動；35,140 套的 ID、split 與數量一致，沒有重複或缺漏 | PASS | [CHECK] reproduction/runs/dataprep_v1_clofix: frozen 2026-10-16T18:07:34Z, 70,358 files unchanged; train 16995 套（溫度檔一致 True）; valid 3000 套（溫度檔一致 True）; test 15145 套（溫度檔一致 True）; 合計 35140；評分 Qwen 35140、Gemma 35140；三因子拆分 35140 |
| 1-3 | 訓練單元：兩組各 35 個訓練單元完成 | PASS | full_20261025T021859Z: PASSED（35/35 組訓練完成）; full_20261018T110611Z: PASSED（35/35 組訓練完成） |
| 1-4 | 表格可由程式重建：第四章報告驗證通過（列數、計算、輸入檔 SHA-256），人工稽核的第二層重算一致 | PASS | full_20261025T021859Z: 驗證 通過，人工稽核 exact; full_20261018T110611Z: 驗證 通過，人工稽核 exact |
| 1-5 | 流程可執行：用碩論作者的資料執行時與正式 run 逐位元相同（檢查的是文件紀錄，不是這次重新計算） | PASS | docs/clean_room_acceptance.md：ACCEPTED, bit-identical to the reference run；README：2026-10-09 驗證，公平子集 ID、題目、表 4-3 與 checkpoint 逐位元相同 |

## 第二層：結果一致性

### 2-1 八項主要指標（正文：修正版）

| 指標 | Δ | p | BH p | 方向 | BH 顯著 |
|---|---|---|---|---|---|
| CP AUC | +0.0162 | 4.06e-06 | 3.24e-05 | 改善 | 是 |
| CP FITB | +0.0118 | 0.00138 | 0.00184 | 改善 | 是 |
| CIR Recall@1 | +0.0021 | 0.0544 | 0.0544 | 改善 | 否 |
| CIR Recall@3 | +0.0035 | 0.00276 | 0.00316 | 改善 | 是 |
| CIR Recall@5 | +0.0067 | 0.00135 | 0.00184 | 改善 | 是 |
| CIR Recall@10 | +0.0128 | 0.000239 | 0.000638 | 改善 | 是 |
| CIR Recall@30 | +0.0203 | 4.55e-05 | 0.000182 | 改善 | 是 |
| CIR Recall@50 | +0.0226 | 0.000772 | 0.00154 | 改善 | 是 |

### 2-2 七項結果一致性檢查

| 檢查 | 前版論文的敘述 | 修正版（主要） | 照原樣（對照） |
|---|---|---|---|
| R01 | 八項主要指標的平均值全部改善 | **成立**：8/8 項改善 | 成立：8/8 項改善 |
| R02 | 八項中七項經 BH 校正後顯著 | **成立**：7/8 項顯著改善；未顯著：CIR Recall@1 | 成立：7/8 項顯著改善；未顯著：CIR Recall@1 |
| R03 | Recall@1 有平均改善但未達校正後顯著 | **符合前版**：Δ +0.0021，BH p = 0.0544 | 符合前版：Δ +0.0013，BH p = 0.216 |
| R04 | Recall@3 仍達校正後顯著 | **成立**：Δ +0.0035，BH p = 0.00316 | 成立：Δ +0.0028，BH p = 0.00374 |
| R05 | Style 是 CP 與 OR 中最大且最穩定的貢獻因素 | **成立**：5 個指標中 Style 居首 5 個；各 seed 中 Style 居首的次數：AUC 5/5、FITB 5/5、R@10 5/5、R@30 5/5、R@50 5/5 | 成立：5 個指標中 Style 居首 5 個；各 seed 中 Style 居首的次數：AUC 5/5、FITB 5/5、R@10 3/5、R@30 5/5、R@50 5/5 |
| R06 | Weather 與 Occasion 的 OR 效果較小，且對 seed 敏感 | **成立**：(a) 效果小於 Style：是；(b) 各 seed 方向有變化：Weather R@10、Weather R@30、Weather R@50、Occasion R@10、Occasion R@50 | 成立：(a) 效果小於 Style：是；(b) 各 seed 方向有變化：Weather R@10、Weather R@30、Weather R@50、Occasion R@10、Occasion R@30、Occasion R@50 |
| R07 | 不得寫成 Weather 與 Occasion 在所有 OR 指標皆有穩定正貢獻 | **成立**：例外：Weather R@10（2/5 seed 正向）；Weather R@30（3/5 seed 正向）；Weather R@50（2/5 seed 正向）；Occasion R@10（2/5 seed 正向）；Occasion R@50（3/5 seed 正向） | 成立：例外：Weather R@10（3/5 seed 正向）；Weather R@30（2/5 seed 正向）；Weather R@50（2/5 seed 正向）；Occasion R@10（3/5 seed 正向）；Occasion R@30（4/5 seed 正向）；Occasion R@50（3/5 seed 正向） |

### 2-3 三個因素的效果（拿掉該因素減去完整描述；負值＝該因素有幫助；修正版）

| 因素 | AUC | FITB | R@10 | R@30 | R@50 |
|---|---|---|---|---|---|
| Weather | -0.0011 | -0.0022 | +0.0011 | -0.0003 | -0.0002 |
| Occasion | -0.0036 | -0.0026 | +0.0006 | -0.0040 | -0.0021 |
| Style | -0.0147 | -0.0146 | -0.0102 | -0.0244 | -0.0307 |

### 2-4 與 2025 年結果的差異（0.005 只作差異描述）

主實驗 16 個平均值最大差 0.0022；公平子集 25 個平均值最大差 0.0126。

| 指標 | 條件 | 2025 | 這次 | 差 |
|---|---|---|---|---|
| cp_auc | original | 0.9268 | 0.9290 | 0.0022 |
| cp_auc | context | 0.9456 | 0.9452 | 0.0004 |
| cp_fitb | original | 0.6357 | 0.6366 | 0.0009 |
| cp_fitb | context | 0.6481 | 0.6484 | 0.0003 |
| or_r1 | original | 0.0138 | 0.0137 | 0.0001 |
| or_r1 | context | 0.0151 | 0.0158 | 0.0007 |
| or_r3 | original | 0.0333 | 0.0327 | 0.0006 |
| or_r3 | context | 0.0372 | 0.0362 | 0.0009 |
| or_r5 | original | 0.0481 | 0.0479 | 0.0002 |
| or_r5 | context | 0.0560 | 0.0546 | 0.0014 |
| or_r10 | original | 0.0782 | 0.0792 | 0.0010 |
| or_r10 | context | 0.0927 | 0.0920 | 0.0007 |
| or_r30 | original | 0.1684 | 0.1675 | 0.0009 |
| or_r30 | context | 0.1885 | 0.1878 | 0.0007 |
| or_r50 | original | 0.2303 | 0.2314 | 0.0011 |
| or_r50 | context | 0.2532 | 0.2541 | 0.0008 |

| 公平子集指標 | 條件 | 2025 | 這次 | 差 |
|---|---|---|---|---|
| auc | original | 0.9121 | 0.9093 | 0.0028 |
| auc | context | 0.9271 | 0.9278 | 0.0007 |
| auc | no_weather | 0.9256 | 0.9267 | 0.0011 |
| auc | no_occasion | 0.9223 | 0.9242 | 0.0019 |
| auc | no_style | 0.9136 | 0.9131 | 0.0006 |
| fitb_acc | original | 0.6121 | 0.6064 | 0.0057 |
| fitb_acc | context | 0.6226 | 0.6241 | 0.0015 |
| fitb_acc | no_weather | 0.6196 | 0.6219 | 0.0023 |
| fitb_acc | no_occasion | 0.6203 | 0.6215 | 0.0012 |
| fitb_acc | no_style | 0.6101 | 0.6095 | 0.0006 |
| recall_at_10 | original | 0.0685 | 0.0694 | 0.0009 |
| recall_at_10 | context | 0.0753 | 0.0797 | 0.0043 |
| recall_at_10 | no_weather | 0.0754 | 0.0808 | 0.0054 |
| recall_at_10 | no_occasion | 0.0790 | 0.0803 | 0.0013 |
| recall_at_10 | no_style | 0.0647 | 0.0695 | 0.0047 |
| recall_at_30 | original | 0.1512 | 0.1576 | 0.0065 |
| recall_at_30 | context | 0.1693 | 0.1765 | 0.0072 |
| recall_at_30 | no_weather | 0.1692 | 0.1762 | 0.0070 |
| recall_at_30 | no_occasion | 0.1710 | 0.1725 | 0.0015 |
| recall_at_30 | no_style | 0.1461 | 0.1521 | 0.0060 |
| recall_at_50 | original | 0.2143 | 0.2180 | 0.0037 |
| recall_at_50 | context | 0.2308 | 0.2434 | 0.0126 |
| recall_at_50 | no_weather | 0.2360 | 0.2432 | 0.0072 |
| recall_at_50 | no_occasion | 0.2350 | 0.2413 | 0.0064 |
| recall_at_50 | no_style | 0.2044 | 0.2127 | 0.0083 |

### 2-5 敏感度：全部資料與排除公式適用範圍外資料

30/30 個比較方向相同；顯著性改變的：stage1 recall_at_5。

| 比較 | 指標 | Δ（全部） | Δ（排除範圍外） | 方向相同 |
|---|---|---|---|---|
| main | recall_at_1 | +0.0021 | +0.0021 | 是 |
| main | recall_at_10 | +0.0128 | +0.0132 | 是 |
| main | recall_at_3 | +0.0035 | +0.0038 | 是 |
| main | recall_at_30 | +0.0203 | +0.0204 | 是 |
| main | recall_at_5 | +0.0067 | +0.0071 | 是 |
| main | recall_at_50 | +0.0226 | +0.0228 | 是 |
| stage1 | recall_at_1 | +0.0012 | +0.0013 | 是 |
| stage1 | recall_at_10 | +0.0103 | +0.0099 | 是 |
| stage1 | recall_at_3 | +0.0030 | +0.0031 | 是 |
| stage1 | recall_at_30 | +0.0189 | +0.0188 | 是 |
| stage1 | recall_at_5 | +0.0046 | +0.0045 | 是 |
| stage1 | recall_at_50 | +0.0254 | +0.0252 | 是 |
| stage2_occasion | recall_at_1 | +0.0007 | +0.0007 | 是 |
| stage2_occasion | recall_at_10 | -0.0006 | -0.0010 | 是 |
| stage2_occasion | recall_at_3 | +0.0010 | +0.0014 | 是 |
| stage2_occasion | recall_at_30 | +0.0040 | +0.0043 | 是 |
| stage2_occasion | recall_at_5 | -0.0009 | -0.0007 | 是 |
| stage2_occasion | recall_at_50 | +0.0021 | +0.0027 | 是 |
| stage2_style | recall_at_1 | +0.0011 | +0.0012 | 是 |
| stage2_style | recall_at_10 | +0.0102 | +0.0097 | 是 |
| stage2_style | recall_at_3 | +0.0041 | +0.0041 | 是 |
| stage2_style | recall_at_30 | +0.0244 | +0.0239 | 是 |
| stage2_style | recall_at_5 | +0.0047 | +0.0047 | 是 |
| stage2_style | recall_at_50 | +0.0307 | +0.0305 | 是 |
| stage2_weather | recall_at_1 | -0.0001 | -0.0001 | 是 |
| stage2_weather | recall_at_10 | -0.0011 | -0.0013 | 是 |
| stage2_weather | recall_at_3 | +0.0014 | +0.0013 | 是 |
| stage2_weather | recall_at_30 | +0.0003 | +0.0001 | 是 |
| stage2_weather | recall_at_5 | -0.0002 | -0.0003 | 是 |
| stage2_weather | recall_at_50 | +0.0002 | +0.0005 | 是 |

### 2-6 人工稽核

兩人一致率 92.7%、kappa 0.76、AC1 0.89（Qwen kappa 0.69、Gemma 0.79）。正文的同題比較：

| 判斷者 | 檢核表 | 人的平均 | 模型平均 | Pearson |
|---|---|---|---|---|
| reviewer_B | qwen | 0.86 | 0.53 | 0.06 |
| reviewer_B | gemma | 0.75 | 0.84 | 0.15 |
| reviewer_A | qwen | 0.85 | 0.53 | -0.00 |
| reviewer_A | gemma | 0.69 | 0.84 | -0.17 |

原始答案封存（SHA-256）：041383cb4e7e653c843700f07c01cbb94d4c462416ad08ad773b1ffe85840936  A38_human_audit_30_manual_results_reviewer_B.csv；a3370f700ab3cd7c1dc7c5fedf9a9ee9f004a17389700d40f17dc76e1386d7ee  A38_human_audit_30_manual_results_reviewer_A.csv。人工稽核的全部輸出在 `reproduction/runs/dataprep_v1_clofix/human_audit/`。

### 2-7 個案範例（決 10）

| 圖 | 個案 | 在新版公平子集 | 前版的敘述 | 新結果 | 依第五節的處理 |
|---|---|---|---|---|---|
| A1 | purse | 是 | Full 明顯優於 Original（前版：21 → 1） | Original 22.4；No-Weather 5.4；No-Occasion 18.2；No-Style 4.0；Full 5.6（五個 seed 平均排名） | 留在正文，圖說的數字改成新結果 |
| A2 | dress | 是 | Full 優於 Original，拿掉 Style 大幅變差（前版：12、No-Style 55、Full 5） | Original 108.6；No-Weather 7.2；No-Occasion 16.2；No-Style 107.8；Full 6.8（五個 seed 平均排名） | 留在正文，圖說的數字改成新結果 |
| A3 | sunglasses | 否 | 失敗案例：Full 比 Original 差（前版：47 → 500） | — | 不在新版公平子集：可放補充資料並標明是歷史個案 |
| 4-14 | gray dress (color shift) | 是 | Original 前五名全黑；Full 時灰色單品排到前面；目標排名 27 → 36 | Original 前五名灰色 0 件、Full 1 件；目標排名 24 → 40 | 現象仍在（Original 前五名沒有灰色，Full 有 1 件；目標排名變差），但灰色單品比前版少，圖說的數字需依新結果改寫 |
